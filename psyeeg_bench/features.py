"""Dynamic EEG/ocular features and within-person baseline normalization."""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch

FEATURE_NAMES = [
    "veog_logvar", "heog_logvar", "veog_logpow_1_10", "heog_logpow_1_10",
    "eog_blink_saccade_logp95diff", "emg_temporal_logpow_70_110",
    "alpha_posterior_logpow_8_12", "perm_entropy_post_central",
    "aperiodic_slope_posterior_2_30",
]


def _as_2d(data) -> np.ndarray:
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError("data must be 1-D (samples) or 2-D (channels x samples)")
    return x


def welch_psd(data, sfreq: float, nperseg_s: float = 4.0, overlap: float = 0.5):
    """Welch PSD along the last axis. Returns (freqs, psd)."""
    data = _as_2d(data)
    n = data.shape[-1]
    nperseg = max(4, min(int(round(nperseg_s * sfreq)), n))
    if nperseg % 2:
        nperseg += 1 if nperseg < n else -1
    nperseg = max(4, min(nperseg, n))
    noverlap = min(int(round(nperseg * overlap)), nperseg - 1)
    f, pxx = welch(data, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1, detrend="constant")
    return f, pxx


def _band_linear_power(data, sfreq, band, nperseg_s=4.0, overlap=0.5, picks=None):
    data = _as_2d(data)
    if picks is not None:
        data = data[np.asarray(picks, dtype=int)]
    f, pxx = welch_psd(data, sfreq, nperseg_s, overlap)
    mask = (f >= band[0]) & (f <= band[1])
    if not np.any(mask):
        raise ValueError(f"No frequency bins in band {band} for sfreq={sfreq}")
    return np.mean(pxx[..., mask], axis=-1)


def band_log_power(data, sfreq: float, band=(8.0, 12.0), nperseg_s: float = 4.0,
                   overlap: float = 0.5, picks=None):
    """log10 of mean Welch power in a frequency band, per channel (or scalar for 1-D)."""
    power = _band_linear_power(data, sfreq, band, nperseg_s, overlap, picks)
    out = np.log10(np.maximum(power, 0.0) + 1e-30)
    return float(out) if np.ndim(out) == 0 else out


def posterior_alpha_logpow(data, sfreq: float, picks=None, band=(8.0, 12.0)) -> float:
    """log10 of posterior-averaged Welch power in the alpha band."""
    data = _as_2d(data)
    if picks is not None:
        data = data[np.asarray(picks, dtype=int)]
    power = _band_linear_power(data, sfreq, band)
    return float(np.log10(np.mean(power) + 1e-30))


def aperiodic_slope(data, sfreq: float, picks=None, f_range=(2.0, 30.0), exclude=(7.0, 14.0)) -> float:
    """OLS slope of log10 posterior-averaged PSD vs log10 frequency excluding the alpha band."""
    data = _as_2d(data)
    if picks is not None:
        data = data[np.asarray(picks, dtype=int)]
    f, pxx = welch_psd(data, sfreq, nperseg_s=4.0, overlap=0.5)
    psd_mean = np.mean(pxx, axis=0)
    mask = (f >= f_range[0]) & (f <= f_range[1]) & ~((f >= exclude[0]) & (f <= exclude[1]))
    if mask.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log10(f[mask]), np.log10(psd_mean[mask] + 1e-30), 1)[0])


def permutation_entropy(x, order: int = 3, delay: int = 1) -> float:
    """Normalized Bandt–Pompe permutation entropy (order 3, delay 1 by default)."""
    x = np.asarray(x, dtype=float).ravel()
    if order < 2 or delay < 1:
        raise ValueError("order must be >= 2 and delay >= 1")
    n = len(x) - (order - 1) * delay
    if n < max(10, order):
        return float("nan")
    cols = [x[i * delay:i * delay + n] for i in range(order)]
    arr = np.stack(cols, axis=1)
    ord_idx = np.argsort(arr, axis=1, kind="stable")
    ranks = np.empty_like(ord_idx)
    rows = np.arange(ord_idx.shape[0])[:, None]
    ranks[rows, ord_idx] = np.arange(order)
    codes = np.zeros(ord_idx.shape[0], dtype=np.int64)
    for j in range(order):
        codes = codes * order + ranks[:, j]
    counts = np.bincount(codes)
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(order)))


def permutation_entropy_channels(data, sfreq: float, picks=None, band=(1.0, 35.0),
                                 bin_s: float = 30.0, order: int = 3, delay: int = 1) -> float:
    """Mean normalized permutation entropy over complete 30-s bins and channels."""
    data = _as_2d(data)
    if picks is not None:
        data = data[np.asarray(picks, dtype=int)]
    nyq = sfreq / 2.0
    if band[1] >= nyq:
        raise ValueError("Upper band edge must be below Nyquist")
    sos = butter(4, [band[0], band[1]], btype="bandpass", fs=sfreq, output="sos")
    if data.shape[-1] <= 3 * (2 * len(sos) + 1):
        return float("nan")
    filt = sosfiltfilt(sos, data, axis=-1)
    bs = int(round(bin_s * sfreq))
    n_bins = filt.shape[-1] // bs
    if n_bins < 1:
        return float("nan")
    vals = []
    for b in range(n_bins):
        s0, s1 = b * bs, (b + 1) * bs
        vals.append(np.mean([permutation_entropy(filt[j, s0:s1], order, delay) for j in range(filt.shape[0])]))
    return float(np.mean(vals))


def notch_filter(data, sfreq: float, freqs=(50.0, 100.0), q: float = 30.0):
    """Zero-phase IIR notch at line harmonics."""
    data = _as_2d(data)
    out = data.copy()
    for f0 in freqs:
        if f0 < sfreq / 2.0:
            b, a = iirnotch(f0, q, fs=sfreq)
            out = filtfilt(b, a, out, axis=-1)
    return out


def emg_70_110_logpow(data, sfreq: float, picks=None, band=(70.0, 110.0),
                      notch_freqs=(50.0, 100.0), notch_q: float = 30.0) -> float:
    """Temporal EMG proxy: log10 mean 70–110 Hz power after notching 50/100 Hz."""
    data = _as_2d(data)
    if picks is not None:
        data = data[np.asarray(picks, dtype=int)]
    if band[1] >= sfreq / 2.0:
        raise ValueError("EMG band upper edge must be below Nyquist")
    filt = notch_filter(data, sfreq, notch_freqs, notch_q)
    power = _band_linear_power(filt, sfreq, band)
    return float(np.log10(np.mean(power) + 1e-30))


def ocular_summary(veog, heog, sfreq: float) -> dict:
    """VEOG/HEOG log variance, 1–10 Hz log power and blink/saccade transient proxy."""
    veog = np.asarray(veog, dtype=float).ravel()
    heog = np.asarray(heog, dtype=float).ravel()
    if len(veog) != len(heog):
        raise ValueError("veog and heog must have equal length")
    def lp(x):
        return float(np.log10(np.mean(_band_linear_power(x, sfreq, (1.0, 10.0))) + 1e-30))
    trans = 0.5 * (np.percentile(np.abs(np.diff(veog)), 95) + np.percentile(np.abs(np.diff(heog)), 95))
    return {
        "veog_logvar": float(np.log10(np.var(veog) + 1e-30)),
        "heog_logvar": float(np.log10(np.var(heog) + 1e-30)),
        "veog_logpow_1_10": lp(veog),
        "heog_logpow_1_10": lp(heog),
        "eog_blink_saccade_logp95diff": float(np.log10(trans + 1e-30)),
    }


def extract_features(data, sfreq: float, channel_names=None,
                     posterior_channels=("O1", "O2", "P3", "P4", "Pz"),
                     pe_channels=("O1", "O2", "P3", "P4", "Pz", "C3", "C4", "Cz"),
                     emg_channels=("T7", "T8", "TP9", "TP10"),
                     veog="VEOG", heog="HEOG") -> OrderedDict:
    """Compute the 9 benchmark features from a segment (channels x samples, µV)."""
    data = _as_2d(data)
    if channel_names is None:
        if data.shape[0] < 6:
            raise ValueError("channel_names required unless data has enough channels")
        # default ordering: VEOG, HEOG, 5 posterior/PE, 4 EMG; caller should pass names for real data
        raise ValueError("channel_names must be provided for extract_features")
    names = list(channel_names)
    idx = {c: names.index(c) for c in set(list(posterior_channels) + list(pe_channels) + list(emg_channels) + [veog, heog])}
    out = OrderedDict()
    eye = ocular_summary(data[idx[veog]], data[idx[heog]], sfreq)
    out.update(eye)
    out["emg_temporal_logpow_70_110"] = emg_70_110_logpow(
        data, sfreq, picks=[idx[c] for c in emg_channels])
    out["alpha_posterior_logpow_8_12"] = posterior_alpha_logpow(
        data, sfreq, picks=[idx[c] for c in posterior_channels])
    out["perm_entropy_post_central"] = permutation_entropy_channels(
        data, sfreq, picks=[idx[c] for c in pe_channels])
    out["aperiodic_slope_posterior_2_30"] = aperiodic_slope(
        data, sfreq, picks=[idx[c] for c in posterior_channels])
    return out


def baseline_normalize(features, baseline_mean, baseline_std=None, mode: str = "difference"):
    """Normalize features against a same-visit baseline (Reposo or ses-01).

    mode='difference': x - baseline_mean
    mode='zscore': (x - baseline_mean) / baseline_std
    """
    x = np.asarray(features, dtype=float)
    mu = np.asarray(baseline_mean, dtype=float)
    if x.shape[-1] != mu.shape[-1]:
        raise ValueError("feature and baseline_mean last dimension mismatch")
    if mode == "difference":
        return x - mu
    if mode == "zscore":
        if baseline_std is None:
            raise ValueError("baseline_std required for mode='zscore'")
        sd = np.asarray(baseline_std, dtype=float)
        if np.any(sd <= 0):
            raise ValueError("baseline_std must be positive")
        return (x - mu) / sd
    raise ValueError("mode must be 'difference' or 'zscore'")
