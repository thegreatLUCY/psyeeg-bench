"""Unit tests for psyeeg-bench required behaviors and core utilities."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

import psyeeg_bench
from psyeeg_bench.splits import LeakGuard, LOPOSplitter, GroupedKFoldSplitter, participant_balanced_weights
from psyeeg_bench.baselines import UnpenalizedClockBaseline, TwoStageResidualRegressor, JointUnpenalizedDesignRidge
from psyeeg_bench.metrics import (
    G_total, G_level, G_dynamics, oof_r2, within_session_residual_r,
    participant_cluster_bootstrap_g, tost_correlation,
)
from psyeeg_bench.ceilings import variance_decomposition, cross_session_consistency, cronbach_alpha
from psyeeg_bench.nulls import iaaft_surrogate, iaaft_surrogates, whole_person_permutation, identity_permutation_test
from psyeeg_bench.features import (
    permutation_entropy, permutation_entropy_channels, posterior_alpha_logpow, aperiodic_slope,
    emg_70_110_logpow, ocular_summary, extract_features, baseline_normalize, FEATURE_NAMES,
)
from psyeeg_bench.power import ar1_noise, make_injected_residual, run_signal_injection
from psyeeg_bench.multiverse import load_spec, expand_grid, spec_sha256, freeze_spec, verify_spec_hash, run_multiverse

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_version_and_exports():
    assert psyeeg_bench.__version__ == "0.1.0"
    assert len(FEATURE_NAMES) == 9


def test_leak_guard_raises_on_overlap_and_allow_leaky():
    groups = np.array(["p1", "p1", "p2", "p2"])
    guard = LeakGuard()
    assert guard.check(groups, [0, 1], [2, 3])["n_overlap"] == 0
    with pytest.raises(ValueError):
        guard.check(groups, [0, 2], [1, 3])
    res = LeakGuard(allow_leaky=True).check(groups, [0, 2], [1, 3])
    assert res["leaky"] and res["n_overlap"] == 2
    # LOPO and GroupedKFold never leak
    for tr, te, p in LOPOSplitter().split(groups):
        assert not (set(groups[tr]) & set(groups[te]))
    for tr, te in GroupedKFoldSplitter(n_splits=2).split(groups):
        assert not (set(groups[tr]) & set(groups[te]))


def test_positive_control_recovery_on_synthetic_data():
    rng = np.random.default_rng(42)
    n_parts, n_bins = 28, 30
    groups, time, vo, dose = [], [], [], []
    alpha = []
    for pi in range(n_parts):
        d = 20.0 if pi % 2 == 0 else 40.0
        for b in range(n_bins):
            groups.append(f"p{pi:02d}")
            time.append((b + 0.5) * 30.0 / 60.0)
            vo.append(float(pi % 2))
            dose.append(d)
        # within-session centered predictive feature
        a = rng.normal(size=n_bins)
        a = (a - a.mean()) / max(a.std(), 1e-9)
        alpha.extend(a.tolist())
    groups = np.array(groups); time = np.array(time); vo = np.array(vo); dose = np.array(dose)
    alpha = np.array(alpha)
    clock_true = 2.0 * np.sin(time * 0.5) + 0.02 * dose * np.cos(time * 0.3) + 0.3 * vo
    y = clock_true + 1.5 * alpha + rng.normal(scale=0.35, size=len(time))
    train_parts = [f"p{pi:02d}" for pi in range(20)]
    test_parts = [f"p{pi:02d}" for pi in range(20, n_parts)]
    tr = np.isin(groups, train_parts); te = np.isin(groups, test_parts)
    X = alpha[:, None] + rng.normal(scale=0.25, size=(len(alpha), 3))
    clock = UnpenalizedClockBaseline().fit(time[tr], vo[tr], dose[tr], y[tr])
    two = TwoStageResidualRegressor(alpha=2.0, weighted=True).fit(
        time[tr], vo[tr], dose[tr], X[tr], y[tr], groups=groups[tr])
    pred_base = clock.predict(time[te], vo[te], dose[te])
    pred_test = two.predict(time[te], vo[te], dose[te], X[te])
    true_res = y[te] - clock_true[te]
    pred_res = pred_test - pred_base
    assert np.isfinite(pred_test).all()
    assert G_total(y[te], pred_base, pred_test, groups[te]) > 5.0
    assert np.corrcoef(pred_res, true_res)[0, 1] > 0.75


def test_joint_unpenalized_design_ridge():
    rng = np.random.default_rng(7)
    n = 240
    time = np.tile((np.arange(20) + 0.5) * 0.5, 12)
    vo = np.repeat(np.arange(12) % 2, 20).astype(float)
    dose = np.repeat(np.where(np.arange(12) % 3 == 0, 40.0, 20.0), 20)
    clock_true = 3.0 * np.sin(time * 0.45) + 0.04 * dose * time + 0.5 * vo
    X_noise = rng.normal(size=(n, 25))
    y = clock_true + 0.0 * X_noise[:, 0]  # pure clock signal
    joint = JointUnpenalizedDesignRidge(alpha=1e7, weighted=False).fit(time, vo, dose, X_noise, y)
    base = UnpenalizedClockBaseline().fit(time, vo, dose, y)
    pred = joint.predict(time, vo, dose, X_noise)
    assert joint.design_n_features_ > 10 and joint.sensor_n_features_ == 25
    assert np.corrcoef(pred, clock_true)[0, 1] > 0.995
    assert np.max(np.abs(pred - base.predict(time, vo, dose))) < 0.05
    # sensor coefficients are penalized relative to design coefficients scale
    assert np.linalg.norm(joint.coef_[joint.design_n_features_:]) < 1e-2


def test_tost_correlation():
    good = tost_correlation(r=0.02, n=100, bound=0.40)
    assert good["p_tost"] < 0.05
    assert good["equivalent_within_bounds"] is True
    assert good["ci90_r"][0] > -0.40 and good["ci90_r"][1] < 0.40
    bad = tost_correlation(r=0.55, n=100, bound=0.40)
    assert bad["equivalent_within_bounds"] is False
    assert bad["p_tost"] > 0.05
    borderline = tost_correlation(r=0.30, n=18, bound=0.40)
    assert borderline["equivalent_within_bounds"] is False


def test_identity_permutation_detects_strong_diagonal():
    n = 8
    rng = np.random.default_rng(11)
    C = rng.normal(scale=0.03, size=(n, n))
    np.fill_diagonal(C, 0.8)
    res = identity_permutation_test(C, n_permutations=400, seed=20261217)
    assert len(res["null_draws"]) == 400
    assert res["observed"] > 0.6
    assert res["p_upper"] < 0.05 and res["p_two_sided"] < 0.05
    # default permutation count and derangement behavior
    sig = inspect.signature(identity_permutation_test)
    assert sig.parameters["n_permutations"].default == 5000
    # random/no-structure matrix should not be significant
    C_null = rng.normal(scale=0.2, size=(n, n))
    np.fill_diagonal(C_null, 0.0)
    res_null = identity_permutation_test(C_null, n_permutations=200, seed=1)
    assert res_null["p_two_sided"] > 0.01


def test_metrics_and_bootstrap_and_ceiling_helpers():
    rng = np.random.default_rng(3)
    # groups/visits: 4 participants, first two have 2 sessions
    groups = np.array(["p1"] * 40 + ["p2"] * 40 + ["p3"] * 20 + ["p4"] * 20)
    visits = np.array(["p1_s1"] * 20 + ["p1_s2"] * 20 + ["p2_s1"] * 20 + ["p2_s2"] * 20 + ["p3_s1"] * 20 + ["p4_s1"] * 20)
    y = rng.normal(size=len(groups))
    pred_base = np.zeros_like(y)
    pred_test = y + rng.normal(scale=0.1, size=len(y))
    assert G_total(y, pred_base, pred_test, groups, visits) > 80.0
    assert 0.0 <= G_dynamics(y, pred_base, pred_test, groups, visits) <= 100.0
    assert np.isfinite(G_level(y, pred_base, pred_test, groups, visits))
    assert oof_r2(y, y) == 1.0
    assert within_session_residual_r(y, y, groups, visits) > 0.999
    bs = participant_cluster_bootstrap_g(y, pred_base, pred_test, groups, visits, metric="g_total", n_boot=200, seed=1)
    assert bs["ci95"][0] < bs["point"] < bs["ci95"][1]
    # ceilings
    alpha = cronbach_alpha(np.array([[10, 11, 9], [20, 19, 21], [30, 31, 29], [40, 39, 41], [50, 49, 51]], float))
    assert alpha["cronbach_alpha"] > 0.9 and alpha["sqrt_alpha_reliability_ceiling"] > 0.9
    A = rng.normal(size=(6, 12)); B = A + rng.normal(scale=0.3, size=A.shape)
    cons = cross_session_consistency(A, B, n_boot=100, seed=1)
    assert cons["self_mean"] > cons["other_mean"]
    # variance decomposition exact partition on synthetic data
    n_sess, n_bins = 12, 10
    subj = np.array([f"s{i}" for i in range(n_sess)])
    doses = np.where(np.arange(n_sess) % 2 == 0, 20.0, 40.0)
    vo = (np.arange(n_sess) % 2).astype(float)
    tt = (np.arange(n_bins) + 0.5) * 0.5
    template = 3 * np.sin(tt * 0.4)[None, :] + (doses[:, None] / 40.0) * 1.5 * np.cos(tt * 0.2)[None, :]
    levels = rng.normal(scale=0.2, size=(n_sess, 1))
    dyn = rng.normal(scale=0.1, size=(n_sess, n_bins))
    Y = template + levels + dyn
    vd = variance_decomposition(Y, subj, doses, vo)
    assert abs(vd["sum_fractions"] - 1.0) < 1e-10
    assert vd["fraction_template"] > 0.5


def test_features_and_baseline_normalization():
    sfreq = 250.0
    t = np.arange(int(sfreq * 40)) / sfreq
    rng = np.random.default_rng(5)
    names = ["VEOG", "HEOG", "O1", "O2", "P3", "P4", "Pz", "C3", "C4", "Cz", "T7", "T8", "TP9", "TP10"]
    data = rng.normal(scale=2.0, size=(len(names), len(t)))
    # alpha oscillation on posterior channels
    data[2:7] += 8.0 * np.sin(2 * np.pi * 10.0 * t)[None, :]
    # line noise + high-frequency burst on EMG channels
    data[10:14] += 4.0 * np.sin(2 * np.pi * 50.0 * t)[None, :] + 2.0 * np.sin(2 * np.pi * 90.0 * t)[None, :]
    feats = extract_features(data, sfreq, channel_names=names)
    assert list(feats.keys()) == FEATURE_NAMES
    assert all(np.isfinite(list(feats.values())))
    assert feats["alpha_posterior_logpow_8_12"] > np.log10(1.0)
    assert feats["emg_temporal_logpow_70_110"] > -2.0
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(baseline_normalize(x, np.array([0.5, 1.5, 2.5]), mode="difference"), [0.5, 0.5, 0.5])
    assert np.allclose(baseline_normalize(x, np.array([0.5, 1.5, 2.5]), np.array([0.5, 0.5, 0.5]), mode="zscore"), [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        baseline_normalize(x, np.array([0.5, 1.5, 2.5]), mode="zscore")
    # permutation entropy: sine has lower PE than white noise
    pe_sine = permutation_entropy(np.sin(2 * np.pi * 5 * t[:1000]))
    pe_noise = permutation_entropy(rng.normal(size=1000))
    assert np.isfinite(pe_sine) and np.isfinite(pe_noise)
    assert 0 <= pe_sine <= pe_noise <= 1.0 + 1e-9


def test_nulls_iaaft_whole_person_and_identity():
    rng = np.random.default_rng(0)
    x = rng.normal(size=256)
    assert inspect.signature(iaaft_surrogates).parameters["n_surrogates"].default == 199
    surr = iaaft_surrogates(x, n_surrogates=5, seed=1, n_iter=5)
    assert surr.shape == (5, 256)
    assert np.allclose(np.mean(surr, axis=1), np.mean(x), atol=1e-8)
    y = rng.normal(size=40)
    groups = np.repeat(["a", "b", "c", "d"], 10)
    # statistic: difference in means between first and last participant blocks
    stat = lambda yy: float(np.mean(yy[groups == "a"]) - np.mean(yy[groups == "d"]))
    wp = whole_person_permutation(stat, y, groups, n_permutations=50, seed=2)
    assert len(wp["null_draws"]) == 50
    assert 0 < wp["p_upper"] <= 1 and 0 < wp["p_lower"] <= 1
    with pytest.raises(ValueError):
        identity_permutation_test(np.eye(2), n_permutations=5)


def test_power_injection_variance_and_correlation_and_fpr():
    rng = np.random.default_rng(9)
    n_sess, n_bins = 8, 20
    alpha = rng.normal(size=(n_sess, n_bins))
    alpha -= alpha.mean(axis=1, keepdims=True)
    noise = ar1_noise(n_sess, n_bins, phi=0.7, variance=1.0, rng=rng)
    for r_true in [0.0, 0.3, 0.5]:
        dyn = make_injected_residual(alpha, noise, r_true, within_variance=2.0)
        assert abs(np.mean(dyn ** 2) - 2.0) < 1e-8
        ac = alpha - alpha.mean(axis=1, keepdims=True)
        dc = dyn - dyn.mean(axis=1, keepdims=True)
        rr = np.sum(ac * dc) / np.sqrt(np.sum(ac * ac) * np.sum(dc * dc))
        assert abs(rr - r_true) < 1e-8
    # run_signal_injection with a trivial metric
    res = run_signal_injection(lambda yy: float(np.mean(yy)), alpha, np.zeros(n_sess),
                               np.zeros((n_sess, n_bins)), phi=0.7, within_variance=2.0,
                               r_levels=(0.0, 0.3), n_draws=4, seed=1)
    assert "r=0.00" in res["results"] and "r=0.30" in res["results"]
    assert abs(res["results"]["r=0.30"]["realized_partial_r_mean"] - 0.3) < 1e-6


def test_multiverse_configs_hash_and_exclusions():
    spec_path = PKG_ROOT / "configs" / "dmt_multiverse_frozen.yaml"
    spec = load_spec(spec_path)
    cells = expand_grid(spec)
    assert len(cells) == 72
    assert len({c["cell_id"] for c in cells}) == 72
    h1 = spec_sha256(spec); h2 = spec_sha256(spec_path)
    assert h1 == h2 and len(h1) == 64
    assert verify_spec_hash(spec, h1)
    out = run_multiverse(spec_path, cell_runner=lambda cell: {"ok": True})
    assert out["spec_sha256"] == h1 and len(out["cells"]) == 72
    exc_path = PKG_ROOT / "configs" / "exclusions.yaml"
    exc = load_spec(exc_path)
    assert exc["dmt_arm1"]["buffer_overflow_recordings_excluded"] == ["s05_ses1", "s07_ses2"]
    assert exc["dmt_arm1"]["aux_sessions_excluded_primary"] == ["s01_ses1", "s02_ses1", "s03_ses1"]
    assert exc["dmt_arm1"]["primary_n_sessions"] == 31
    assert exc["psi_connect_arm2"]["resting_state_primary_n"] == 53
    assert exc["psi_connect_arm2"]["video_segment_excluded"] is True
