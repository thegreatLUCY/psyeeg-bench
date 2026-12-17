"""AR(1) signal-injection sensitivity and r=0 false-positive-rate calibration."""
from __future__ import annotations

import numpy as np


def ar1_noise(n_sessions: int, n_bins: int, phi: float, variance: float,
              rng: np.random.Generator, center: bool = True) -> np.ndarray:
    """Stationary Gaussian AR(1) noise, one series per session (sessions x bins)."""
    if not (-1.0 < phi < 1.0):
        raise ValueError("phi must be in (-1, 1)")
    if variance <= 0:
        raise ValueError("variance must be positive")
    sd_innov = np.sqrt(variance * (1.0 - phi ** 2))
    out = np.empty((int(n_sessions), int(n_bins)), dtype=float)
    for s in range(int(n_sessions)):
        e = rng.normal(0.0, sd_innov, int(n_bins))
        x = np.empty(int(n_bins), dtype=float)
        x[0] = rng.normal(0.0, np.sqrt(variance))
        for t in range(1, int(n_bins)):
            x[t] = phi * x[t - 1] + e[t]
        if center:
            x -= x.mean()
        out[s] = x
    return out


def make_injected_residual(alpha_within, noise, r_true: float, within_variance: float) -> np.ndarray:
    """Construct synthetic within-session residual dynamics with EXACT pooled partial r.

    alpha_within and noise are (n_sessions, n_bins) matrices. Alpha and noise are centered
    within each session; noise is orthogonalized to alpha within each session. The returned
    dynamics have pooled mean square equal to ``within_variance`` and pooled within-session
    Pearson correlation with alpha equal to ``r_true`` (up to floating point).
    """
    A = np.asarray(alpha_within, dtype=float).copy()
    N = np.asarray(noise, dtype=float).copy()
    if A.shape != N.shape or A.ndim != 2:
        raise ValueError("alpha_within and noise must be equal-shaped 2D arrays")
    if not (-1.0 <= r_true <= 1.0):
        raise ValueError("r_true must lie in [-1, 1]")
    if within_variance <= 0:
        raise ValueError("within_variance must be positive")
    A -= A.mean(axis=1, keepdims=True)
    N -= N.mean(axis=1, keepdims=True)
    # orthogonalize noise to alpha in each session
    for s in range(A.shape[0]):
        denom = float(np.sum(A[s] * A[s]))
        if denom > 0:
            N[s] -= (np.sum(N[s] * A[s]) / denom) * A[s]
    A2 = float(np.mean(A ** 2))
    N2 = float(np.mean(N ** 2))
    if A2 <= 0 or N2 <= 0:
        raise ValueError("alpha_within and noise must have nonzero within-session variance")
    slope = r_true * np.sqrt(within_variance / A2)
    gamma = np.sqrt(max(1.0 - r_true ** 2, 0.0) * within_variance / N2)
    return slope * A + gamma * N


def _pooled_within_corr(a, b):
    A = np.asarray(a, float); B = np.asarray(b, float)
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(A * A) * np.sum(B * B))
    return float(np.sum(A * B) / den) if den > 0 else float("nan")


def run_signal_injection(metric_fn, alpha_within, session_offsets, template,
                         phi: float, within_variance: float,
                         r_levels=(0.0, 0.30, 0.50), n_draws: int = 200, seed: int = 20261217) -> dict:
    """Monte Carlo signal-injection power/FPR calibration curve.

    Parameters
    ----------
    metric_fn : callable
        Called as ``metric_fn(y_synth)`` and returns either a scalar float or a dict
        of scalar metrics. For dicts, summary statistics are computed for each key.
    alpha_within : (n_sessions, n_bins) real normalized alpha feature (within-session signal template).
    session_offsets : (n_sessions,) or (n_sessions, n_bins) real level offsets.
    template : (n_sessions, n_bins) or (n_sessions*n_bins,) clock+dose M0 template.
    phi, within_variance : AR(1) coefficient and within-session residual variance matched to real data.
    r_levels : injected true within-session partial correlations.
    n_draws : Monte Carlo draws per r.
    seed : base seed; draw seed is SeedSequence([seed, int(round(r*100)), draw]).
    """
    A = np.asarray(alpha_within, dtype=float)
    if A.ndim != 2:
        raise ValueError("alpha_within must be sessions x bins")
    n_sessions, n_bins = A.shape
    L = np.asarray(session_offsets, dtype=float)
    if L.ndim == 1:
        L = np.repeat(L[:, None], n_bins, axis=1)
    T = np.asarray(template, dtype=float)
    if T.ndim == 1:
        T = T.reshape(n_sessions, n_bins)
    out = {"r_levels": list(r_levels), "n_draws": int(n_draws), "seed": int(seed),
           "results": {}}
    for r_true in r_levels:
        values = None
        realized_r = []
        for di in range(int(n_draws)):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(round(float(r_true) * 100)), di]))
            noise = ar1_noise(n_sessions, n_bins, phi, within_variance, rng)
            dyn = make_injected_residual(A, noise, float(r_true), within_variance)
            realized_r.append(_pooled_within_corr(A, dyn))
            y_synth = (T + L + dyn).ravel()
            res = metric_fn(y_synth)
            if isinstance(res, dict):
                if values is None:
                    values = {k: [] for k in res.keys()}
                for k, v in res.items():
                    values[k].append(float(v))
            else:
                if values is None:
                    values = {"metric": []}
                values["metric"].append(float(res))
        summary = {}
        for k, vals in values.items():
            a = np.asarray(vals, float)
            summary[k] = {
                "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                "median": float(np.median(a)), "q2.5": float(np.percentile(a, 2.5)),
                "q97.5": float(np.percentile(a, 97.5)), "fraction_positive": float(np.mean(a > 0)),
                "mean_ci_lower": None,
            }
        out["results"][f"r={float(r_true):.2f}"] = {
            "r_true": float(r_true), "realized_partial_r_mean": float(np.mean(realized_r)),
            "summary": summary,
        }
    return out
