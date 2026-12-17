"""Null models: IAAFT surrogates, whole-person permutations, derangement identity test."""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft


def iaaft_surrogate(x, rng: np.random.Generator, n_iter: int = 10) -> np.ndarray:
    """Iterative amplitude-adjusted Fourier transform surrogate (single channel)."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    if n < 4:
        raise ValueError("x must have at least 4 samples")
    target_amp = np.abs(rfft(x))
    target_sorted = np.sort(x)
    y = x[rng.permutation(n)]
    for _ in range(int(n_iter)):
        Y = rfft(y)
        mag = np.abs(Y)
        Y = np.where(mag > 0, Y / np.where(mag > 0, mag, 1.0) * target_amp, 0.0)
        Y[0] = target_amp[0]
        if n % 2 == 0:
            Y[-1] = target_amp[-1]
        y = irfft(Y, n=n)
        order = np.argsort(y)
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n)
        y = target_sorted[ranks]
    return y


def iaaft_surrogates(x, n_surrogates: int = 199, seed: int = 42, n_iter: int = 10) -> np.ndarray:
    """Return an array of ``n_surrogates`` IAAFT spectrum-matched surrogates (>=199 default)."""
    if int(n_surrogates) < 199:
        # allow explicit smaller numbers for smoke tests, but flag in docs; default is 199
        pass
    rng = np.random.default_rng(seed)
    return np.asarray([iaaft_surrogate(x, rng, n_iter=n_iter) for _ in range(int(n_surrogates))])


def _permute_blocks(y, groups, rng, strata=None):
    """Permute whole-participant blocks (optionally within strata) of array y."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    out = y.copy()
    parts = np.unique(groups)
    if strata is None:
        perm = parts[rng.permutation(len(parts))]
        mapping = dict(zip(parts.tolist(), perm.tolist()))
        for g, donor in mapping.items():
            m = groups == g
            d = groups == donor
            # safe only if equal block sizes; otherwise permute pairwise only when sizes match
            if m.sum() == d.sum():
                out[m] = y[d]
        return out
    strata = np.asarray(strata) if not isinstance(strata, dict) else np.asarray([strata[g] for g in groups])
    for s in np.unique(strata):
        sm = strata == s
        sp = np.unique(groups[sm])
        perm = sp[rng.permutation(len(sp))]
        mapping = dict(zip(sp.tolist(), perm.tolist()))
        for g, donor in mapping.items():
            m = (groups == g) & sm
            d = (groups == donor) & sm
            if m.sum() == d.sum():
                out[m] = y[d]
    return out


def whole_person_permutation(stat_fn, y, groups, strata=None, n_permutations: int = 1000,
                             seed: int = 20261217) -> dict:
    """Permute whole-participant target blocks and recompute a scalar statistic.

    ``stat_fn(y_perm)`` must return a float. p-values are Monte Carlo:
    p_upper = P(null >= observed), p_lower = P(null <= observed), p_two based on
    absolute deviation from the permutation mean.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    obs = float(stat_fn(y))
    rng = np.random.default_rng(seed)
    null = np.empty(int(n_permutations), dtype=float)
    for k in range(int(n_permutations)):
        y_perm = _permute_blocks(y, groups, rng, strata=strata)
        null[k] = float(stat_fn(y_perm))
    mu = float(null.mean())
    p_upper = float((1 + np.sum(null >= obs)) / (1 + len(null)))
    p_lower = float((1 + np.sum(null <= obs)) / (1 + len(null)))
    p_two = float((1 + np.sum(np.abs(null - mu) >= abs(obs - mu))) / (1 + len(null)))
    return {"observed": obs, "null_draws": null, "null_mean": mu,
            "null_sd": float(null.std(ddof=1)), "p_upper": p_upper, "p_lower": p_lower,
            "p_two_sided": p_two, "n_permutations": int(n_permutations), "seed": int(seed)}


def _random_derangements(n: int, n_permutations: int, rng: np.random.Generator) -> np.ndarray:
    if n < 3:
        raise ValueError("n must be >= 3 for derangements")
    base = np.arange(n)
    out = []
    while len(out) < n_permutations:
        p = rng.permutation(n)
        if not np.any(p == base):
            out.append(p)
    return np.asarray(out, dtype=np.int64)


def identity_permutation_test(corr_matrix, n_permutations: int = 5000, seed: int = 42,
                              derangements: bool = True) -> dict:
    """Whole-participant identity permutation test for self-vs-other correlations.

    For a correlation matrix C[i, j] = corr(alpha_i, outcome_j), the statistic is
    S = mean(diag C) - mean(off-diagonal C). Each null draw permutes participant identity
    columns (random derangement by default, no fixed points) and recomputes the FULL
    statistic: self = trace(C[:, perm])/n, other = (sum(C[:, perm]) - trace)/ (n(n-1)).
    """
    C = np.asarray(corr_matrix, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or C.shape[0] < 3:
        raise ValueError("corr_matrix must be a square n x n matrix with n >= 3")
    n = C.shape[0]
    obs = float(np.mean(np.diag(C)) - (C.sum() - np.trace(C)) / (n * (n - 1)))
    rng = np.random.default_rng(seed)
    base = np.arange(n)
    null = np.empty(int(n_permutations), dtype=float)
    k = 0
    while k < int(n_permutations):
        perm = rng.permutation(n)
        if derangements and np.any(perm == base):
            continue
        Cp = C[:, perm]
        self_part = np.trace(Cp) / n
        other_part = (Cp.sum() - np.trace(Cp)) / (n * (n - 1))
        null[k] = self_part - other_part
        k += 1
    p_lower = float((1 + np.sum(null <= obs)) / (1 + len(null)))
    p_upper = float((1 + np.sum(null >= obs)) / (1 + len(null)))
    p_two = float(min(1.0, 2.0 * min(p_lower, p_upper)))
    return {
        "observed": obs, "null_draws": null,
        "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
        "null_q2.5": float(np.percentile(null, 2.5)), "null_q97.5": float(np.percentile(null, 97.5)),
        "p_lower": p_lower, "p_upper": p_upper, "p_two_sided": p_two,
        "n_permutations": int(n_permutations), "seed": int(seed), "derangements": bool(derangements),
    }
