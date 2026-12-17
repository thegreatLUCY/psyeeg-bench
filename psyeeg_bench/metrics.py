"""Participant-equal metrics, participant-cluster bootstrap, and TOST equivalence."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _parts(groups):
    arr = np.asarray(groups)
    try:
        return sorted(np.unique(arr).tolist())
    except Exception:
        return sorted(np.unique(arr).tolist(), key=str)


def _visit_ids(visits, n):
    return np.arange(n) if visits is None else np.asarray(visits)


def _session_arrays(y, pred, groups, visits=None):
    """Return per-participant arrays: MAE, level abs error, within-session dynamics MAE."""
    y = np.asarray(y, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    groups = np.asarray(groups)
    visits = _visit_ids(visits, len(y))
    if not (len(y) == len(pred) == len(groups) == len(visits)):
        raise ValueError("y, pred, groups and visits must have equal length")
    parts = _parts(groups)
    mae = np.zeros(len(parts)); level = np.zeros(len(parts)); dyn = np.zeros(len(parts))
    for pi, p in enumerate(parts):
        gm = groups == p
        vs = list(dict.fromkeys(visits[gm].tolist()))
        m_l, l_l, d_l = [], [], []
        for v in vs:
            m = gm & (visits == v)
            if not np.any(m):
                continue
            yv, pv = y[m], pred[m]
            m_l.append(float(np.mean(np.abs(yv - pv))))
            ym, pm = float(yv.mean()), float(pv.mean())
            l_l.append(abs(pm - ym))
            d_l.append(float(np.mean(np.abs((yv - ym) - (pv - pm)))))
        mae[pi] = np.mean(m_l); level[pi] = np.mean(l_l); dyn[pi] = np.mean(d_l)
    return parts, {"mae": mae, "level": level, "dyn": dyn}


def _g_from_arrays(base, test):
    return float(100.0 * (1.0 - np.mean(test) / np.mean(base)))


def G_total(y, pred_base, pred_test, groups, visits=None) -> float:
    """Equal-weighted participant relative MAE gain (full outcome)."""
    _, bb = _session_arrays(y, pred_base, groups, visits)
    _, tt = _session_arrays(y, pred_test, groups, visits)
    return _g_from_arrays(bb["mae"], tt["mae"])


def G_level(y, pred_base, pred_test, groups, visits=None) -> float:
    """Same gain computed on per-session mean absolute error (level)."""
    _, bb = _session_arrays(y, pred_base, groups, visits)
    _, tt = _session_arrays(y, pred_test, groups, visits)
    return _g_from_arrays(bb["level"], tt["level"])


def G_dynamics(y, pred_base, pred_test, groups, visits=None) -> float:
    """Same gain computed on within-session demeaned MAE (dynamics)."""
    _, bb = _session_arrays(y, pred_base, groups, visits)
    _, tt = _session_arrays(y, pred_test, groups, visits)
    return _g_from_arrays(bb["dyn"], tt["dyn"])


def oof_r2(y, pred) -> float:
    """Pooled out-of-fold R² = 1 - SSE/SST."""
    y = np.asarray(y, float).ravel(); pred = np.asarray(pred, float).ravel()
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - pred) ** 2) / sst)


def within_session_residual_r(y, pred, groups, visits=None) -> float:
    """Mean over participants of participant-pooled within-session demeaned Pearson r."""
    y = np.asarray(y, float).ravel(); pred = np.asarray(pred, float).ravel()
    groups = np.asarray(groups); visits = _visit_ids(visits, len(y))
    parts = _parts(groups)
    rs = []
    for p in parts:
        gm = groups == p
        vs = list(dict.fromkeys(visits[gm].tolist()))
        dy, dp = [], []
        for v in vs:
            m = gm & (visits == v)
            yv = y[m]; pv = pred[m]
            dy.append(yv - yv.mean()); dp.append(pv - pv.mean())
        yv = np.concatenate(dy); pv = np.concatenate(dp)
        den = np.sqrt(np.sum(yv * yv) * np.sum(pv * pv))
        rs.append(np.sum(yv * pv) / den if den > 0 else np.nan)
    return float(np.nanmean(rs))


def participant_cluster_bootstrap_g(y, pred_base, pred_test, groups, visits=None,
                                    metric: str = "g_total", n_boot: int = 5000,
                                    seed: int = 20261217) -> dict:
    """Participant-cluster bootstrap 95% CI for G_total / G_level / G_dynamics.

    Resamples participants with replacement (predictions are held fixed).
    """
    key = {"g_total": "mae", "g_level": "level", "g_dynamics": "dyn"}.get(metric.lower())
    if key is None:
        raise ValueError("metric must be 'g_total', 'g_level' or 'g_dynamics'")
    _, bb = _session_arrays(y, pred_base, groups, visits)
    _, tt = _session_arrays(y, pred_test, groups, visits)
    base = bb[key]; test = tt[key]
    point = _g_from_arrays(base, test)
    rng = np.random.default_rng(seed)
    n = len(base)
    idx = rng.integers(0, n, (n_boot, n))
    draws = 100.0 * (1.0 - test[idx].mean(axis=1) / base[idx].mean(axis=1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"metric": metric, "point": point, "ci95": [float(lo), float(hi)],
            "n_boot": int(n_boot), "seed": int(seed), "draws": draws}


def tost_correlation(r: float, n: int, bound: float = 0.40, alpha: float = 0.05) -> dict:
    """Two one-sided Fisher-z TOST for equivalence of a Pearson correlation within ±bound."""
    if not (-1.0 < r < 1.0):
        raise ValueError("r must be strictly between -1 and 1")
    if n <= 3:
        raise ValueError("n must be > 3")
    if bound <= 0 or bound >= 1:
        raise ValueError("bound must lie in (0, 1)")
    z = float(np.arctanh(r))
    se = 1.0 / np.sqrt(n - 3.0)
    z_low, z_high = np.arctanh(-abs(bound)), np.arctanh(abs(bound))
    p_low = float(1.0 - stats.norm.cdf((z - z_low) / se))   # H0: r <= -bound
    p_high = float(stats.norm.cdf((z - z_high) / se))        # H0: r >= +bound
    p_tost = float(max(p_low, p_high))
    z90 = stats.norm.ppf(0.95)
    ci90 = [float(np.tanh(z - z90 * se)), float(np.tanh(z + z90 * se))]
    return {
        "r": float(r), "n": int(n), "bound": float(abs(bound)),
        "fisher_z": z, "se": float(se),
        "p_lower_bound": p_low, "p_upper_bound": p_high, "p_tost": p_tost,
        "ci90_r": ci90,
        "equivalent_within_bounds": bool(p_tost < alpha and ci90[0] > -abs(bound) and ci90[1] < abs(bound)),
    }
