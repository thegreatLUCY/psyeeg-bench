"""Target-consistency ceilings: variance decomposition, cross-session consistency, alpha."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _safe_corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def variance_decomposition(Y, subjects, doses, visit_orders, n_boot: int = 5000, seed: int = 20261217) -> dict:
    """LOPO dose-scaled template vs per-session level vs within-session dynamics.

    Y: (n_sessions, n_bins). Produces the exact sequential partition:
    template fraction = 1 - SS(y-T)/SS_total; session level = sum_s n_bins * mean_t(y-T)^2 / SS_total;
    dynamics = remaining sum of squared within-session deviations / SS_total. Fractions sum to 1.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2:
        raise ValueError("Y must be sessions x bins")
    n_sess, n_bins = Y.shape
    subjects = np.asarray(subjects)
    doses = np.asarray(doses, float).ravel()
    visits = np.asarray(visit_orders, float).ravel()
    if not (len(subjects) == len(doses) == len(visits) == n_sess):
        raise ValueError("metadata lengths must match rows of Y")
    T = np.zeros_like(Y)
    for i in range(n_sess):
        mask = subjects != subjects[i]
        if mask.sum() < 3:
            raise ValueError("Need at least 3 other training sessions for LOPO template")
        Xtr = np.column_stack([np.ones(mask.sum()), doses[mask], visits[mask]])
        xte = np.array([1.0, doses[i], visits[i]])
        for t in range(n_bins):
            beta, _, _, _ = np.linalg.lstsq(Xtr, Y[mask, t], rcond=None)
            T[i, t] = float(xte @ beta)
    resid = Y - T
    L = resid.mean(axis=1)
    d = resid - L[:, None]
    sst = float(np.sum((Y - Y.mean()) ** 2))
    ss_res = float(np.sum(resid ** 2))
    ss_level = float(np.sum(L ** 2) * n_bins)
    ss_dyn = float(np.sum(d ** 2))
    return {
        "fraction_template": float(1.0 - ss_res / sst),
        "fraction_session_level": float(ss_level / sst),
        "fraction_residual_dynamics": float(ss_dyn / sst),
        "sum_fractions": float((1.0 - ss_res / sst) + (ss_level + ss_dyn) / sst),
        "template": T,
        "session_levels": L,
        "residual_dynamics": d,
    }


def cross_session_consistency(dyn_a, dyn_b, n_boot: int = 5000, seed: int = 20261217) -> dict:
    """Self vs other cross-session correlation of paired dynamics (participants x bins)."""
    A = np.asarray(dyn_a, dtype=float); B = np.asarray(dyn_b, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape != B.shape:
        raise ValueError("dyn_a and dyn_b must be equal-shaped participants x bins matrices")
    n, n_bins = A.shape
    if n < 3:
        raise ValueError("at least 3 paired participants required")
    self_r = np.array([_safe_corr(A[i], B[i]) for i in range(n)])
    cross = np.array([[_safe_corr(A[i], B[j]) if i != j else np.nan for j in range(n)] for i in range(n)])
    other_r = np.array([np.nanmean(cross[i]) for i in range(n)])
    diff = self_r - other_r
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    draws_self = self_r[idx].mean(axis=1)
    draws_other = other_r[idx].mean(axis=1)
    draws_diff = diff[idx].mean(axis=1)
    return {
        "n_participants": int(n),
        "self_r_per_participant": self_r,
        "other_r_per_participant": other_r,
        "self_minus_other_per_participant": diff,
        "self_mean": float(np.mean(self_r)), "self_median": float(np.median(self_r)),
        "self_mean_ci95": [float(np.percentile(draws_self, 2.5)), float(np.percentile(draws_self, 97.5))],
        "other_mean": float(np.mean(other_r)),
        "other_mean_ci95": [float(np.percentile(draws_other, 2.5)), float(np.percentile(draws_other, 97.5))],
        "self_minus_other_mean": float(np.mean(diff)),
        "self_minus_other_ci95": [float(np.percentile(draws_diff, 2.5)), float(np.percentile(draws_diff, 97.5))],
        "n_boot": int(n_boot), "seed": int(seed),
    }


def cronbach_alpha(X) -> dict:
    """Cronbach's alpha, standardized alpha, item statistics and sqrt(alpha) ceiling."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError("X must be n x k with k >= 2 items")
    Xc = X[np.isfinite(X).all(axis=1)]
    n, k = Xc.shape
    if n < 3:
        raise ValueError("need at least 3 complete cases")
    item_var = Xc.var(axis=0, ddof=1)
    total_var = Xc.sum(axis=1).var(ddof=1)
    if total_var <= 0:
        raise ValueError("total score variance is zero")
    alpha = float(k / (k - 1.0) * (1.0 - item_var.sum() / total_var))
    corr = np.corrcoef(Xc.T)
    rbar = float((corr.sum() - k) / (k * (k - 1.0)))
    alpha_std = float(k * rbar / (1.0 + (k - 1.0) * rbar)) if (1.0 + (k - 1.0) * rbar) != 0 else float("nan")
    item_total = [float(_safe_corr(Xc[:, j], Xc.sum(axis=1) - Xc[:, j])) for j in range(k)]
    return {
        "n_complete": int(n), "k_items": int(k),
        "item_variances": item_var.tolist(), "total_variance": float(total_var),
        "mean_inter_item_r": rbar, "item_total_r": item_total,
        "cronbach_alpha": alpha,
        "cronbach_alpha_standardized": alpha_std,
        "sqrt_alpha_reliability_ceiling": float(math.sqrt(max(alpha, 0.0))),
    }
