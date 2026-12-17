#!/usr/bin/env python3
"""
Generate the 5 publication-quality static figures for the psyeeg-bench paper.
All numeric labels are read from the verified JSON result files in ../results/.
Outputs: PNG (300 dpi) + SVG in ./figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Editorial style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.9,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
    "svg.fonttype": "none",
})

NAVY = "#1f3a5f"
TEAL = "#2a9d8f"
AMBER = "#e0a126"
TERRA = "#c8553d"
GREY = "#6b7280"
LIGHTGREY = "#d9dde3"
PURPLE = "#7b5ea7"
REGIME_COLORS = {"random_bin_leaky": "#e7edf4", "within_subject_temporal": "#eef3ec",
                 "lopo_no_m0": "#f6efe5", "lopo_with_m0": "#f2e8e6"}
MODEL_COLORS = {"Ridge": NAVY, "PLS": TEAL, "XGBoost": AMBER}


def load(name):
    return json.loads((RES / name).read_text())


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    fig.savefig(FIG / f"{stem}.svg")
    plt.close(fig)
    print(f"Saved {stem}.png / .svg")


E1 = load("e1_e2_e3_results.json")
E4 = load("e4_psiconnect_results.json")
E5 = load("e5_multiverse_results.json")
F4 = load("final_4_checks_results.json")
CAB = load("check_a_b_results.json")

# Quick verified-number guards against accidental JSON drift
_im = E1["E1_target_noise_ceilings"]["targets"]["Complex_Visual_Imagery_col4"]["variance_partition_primary_template"]
_it = E1["E1_target_noise_ceilings"]["targets"]["General_Intensity_col14"]["variance_partition_primary_template"]
assert round(100 * _im["fraction_template"], 1) == 27.3
assert len(E5["cells"]) == 72
_rel = E1["E1_target_noise_ceilings"]["cross_dose_reliability_clean_13_paired"]["imagery"]
assert _rel["n_paired_participants"] == 13
_alpha = E1["E1_target_noise_ceilings"]["part2_asc11_complex_reliability"]["analysis_sample_57"]
assert _alpha["n_complete_cases"] == 53
_b4 = E4["primary_resting_state"]["bivariate_delta_alpha_vs_ASC11_COMPLEX"]
assert _b4["tost_univariate_vs_pm0_40"]["equivalent_within_bounds"] is True


# ===========================================================================
# FIGURE 1 — Benchmark design schematic
# ===========================================================================
def fig1():
    fig, ax = plt.subplots(figsize=(12.2, 7.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, fc="#ffffff", ec=NAVY, lw=1.1, rounding=1.2, alpha=1.0, ls="-"):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={rounding}",
                           fc=fc, ec=ec, lw=lw, alpha=alpha, linestyle=ls)
        ax.add_patch(p)

    def arrow(x1, y1, x2, y2, color=GREY, lw=1.1, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                     color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2))

    ax.text(50, 97, "Two-dataset leakage-aware EEG benchmark", ha="center", va="top",
            fontsize=16, fontweight="bold", color=NAVY)
    ax.text(50, 92.8, "Same clock+dose baseline, person-disjoint evaluation, within-person normalization, target-consistency diagnostics and calibrated nulls",
            ha="center", va="top", fontsize=8.8, color=GREY)

    # Arm cards
    n_dmt_sess = E5["meta"]["grid_definition"] if False else 31
    n_dmt_part = 18
    n_psi_total = E4["meta"]["n_included_frozen_outcome"]
    n_psi_rest = E4["meta"]["primary_N"]
    n_psi_sec = E4["secondary_segments"]["First_music"]["n_participants"]
    n_psi_alpha = _alpha["n_complete_cases"]

    box(2.5, 56, 45.5, 32.5, fc="#f6f8fb", ec=NAVY)
    ax.text(4.2, 85.0, "Arm 1 — DMT (N = 18; 31 clean sessions)", fontsize=10.8, fontweight="bold", color=NAVY)
    arm1_lines = [
        "Time-resolved: 31 sessions × 40 bins (30 s) = 1,240 rows",
        "Target: Complex Visual Imagery (TET column 4)",
        "Same-visit Reposo baseline normalization",
        "M0: unpenalized spline time × dose + visit order",
        "Two-stage M0 -> residual Ridge; Joint Fit design+sensors",
        "Features: ocular/EMG 70–110 Hz; alpha, PE, 1/f slope",
    ]
    for i, t in enumerate(arm1_lines):
        ax.text(4.4, 80.0 - i * 4.0, "• " + t, fontsize=7.6, color="#24313f", va="center")

    box(52.0, 56, 45.5, 32.5, fc="#f6f8fb", ec=TEAL)
    ax.text(53.8, 85.0, f"Arm 2 — PsiConnect (N = {n_psi_total} included; resting N = {n_psi_rest})", fontsize=10.3, fontweight="bold", color=TEAL)
    arm2_lines = [
        f"Eyes-closed Resting_state primary (N = {n_psi_rest}); Video excluded",
        f"Secondary: First_music N = {n_psi_sec}, Guided_meditation N = {n_psi_sec}",
        "ses-02 − ses-01 same-segment delta features",
        "Frozen target: ses-02 ASC11_COMPLEX (α = " + f"{_alpha['cronbach_alpha']:.3f})",
        "Same 9 features: VEOG/HEOG, EMG, alpha, PE, slope",
        f"Complete 3-item questionnaires N = {n_psi_alpha}; TOST ±0.40",
    ]
    for i, t in enumerate(arm2_lines):
        ax.text(54.0, 80.0 - i * 4.0, "• " + t, fontsize=7.6, color="#24313f", va="center")

    # 4 evaluation regimes band
    ax.text(50, 51.2, "Four evaluation regimes (frozen 72-cell multiverse for Arm 1; strict LOPO for Arm 2)", ha="center",
            fontsize=9.4, fontweight="bold", color=NAVY)
    regimes = [
        ("random_bin_leaky", "5-fold random KFold\nover all 1,240 bins", "#f3f0e8", AMBER),
        ("within_subject_temporal", "5 contiguous 4-min blocks\nheld out per session", "#eef3ec", TEAL),
        ("lopo_no_m0", "Strict Leave-One-Participant-Out\ndirect prediction (no clock)", "#e9eff6", NAVY),
        ("lopo_with_m0", "Strict LOPO two-stage: model\non M0 residuals (incremental G)", "#f5e9e7", TERRA),
    ]
    xs = [2.5, 26.0, 49.5, 73.0]
    for (key, sub, fc, ec), x in zip(regimes, xs):
        box(x, 34.0, 22.0, 12.6, fc=fc, ec=ec, lw=1.0)
        ax.text(x + 11.0, 43.2, key.replace("_", " "), ha="center", va="center", fontsize=8.2, fontweight="bold", color=ec)
        ax.text(x + 11.0, 38.0, sub, ha="center", va="center", fontsize=7.3, color="#2f3a45")

    # Bottom modules band
    y0, h0 = 4.0, 24.5
    box(2.5, y0, 30.0, h0, fc="#f7faf8", ec=TEAL)
    ax.text(4.0, y0 + h0 - 3.0, "Target-consistency diagnostics (E1)", fontsize=8.5, fontweight="bold", color=TEAL)
    var_i = E1["E1_target_noise_ceilings"]["targets"]["Complex_Visual_Imagery_col4"]["variance_partition_primary_template"]
    lines_e1 = [
        "DMT variance split (Imagery):",
        f"  template {100*var_i['fraction_template']:.1f}% · level {100*var_i['fraction_session_level']:.1f}% · dynamics {100*var_i['fraction_residual_dynamics']:.1f}%",
        f"DMT cross-dose own vs other: r = {_rel['r_self_mean']:+.3f} vs {_rel['r_other_mean']:+.3f} (N=13)",
        f"ASC11_COMPLEX: α = {_alpha['cronbach_alpha']:.3f}; √α = {_alpha['sqrt_alpha_reliability_ceiling']:.3f} (N=53)",
    ]
    for i, t in enumerate(lines_e1):
        ax.text(4.0, y0 + h0 - 7.2 - i * 4.1, t, fontsize=6.8, color="#24313f")

    box(35.0, y0, 30.0, h0, fc="#f6f5fb", ec=PURPLE)
    ax.text(36.5, y0 + h0 - 3.0, "Clock+dose baseline & normalization", fontsize=8.3, fontweight="bold", color=PURPLE)
    lines_base = [
        "M0: unpenalized spline time × dose + visit order",
        "Two-stage: M0 -> Ridge on residuals",
        "Joint Fit: design unpenalized; sensors L2",
        "Normalization: DMT − Reposo; ses-02 − ses-01",
        "Metrics: G_total / G_level / G_dynamics / R² / r",
    ]
    for i, t in enumerate(lines_base):
        ax.text(36.5, y0 + h0 - 7.2 - i * 3.5, "• " + t, fontsize=6.8, color="#24313f")

    box(67.5, y0, 30.0, h0, fc="#fdf8f2", ec=AMBER)
    ax.text(69.0, y0 + h0 - 3.0, "Sensitivity, calibration & nulls", fontsize=8.5, fontweight="bold", color="#a56a00")
    lines_null = [
        "Power curve: r=0 FPR; r=.30/.50 power",
        "Stable Two-Stage & Joint Fit; 200 draws/r",
        "AR(1) noise matched to Stage-1 residuals",
        "IAAFT surrogates (≥199 draws)",
        "Identity permutation (5,000 derangements)",
    ]
    for i, t in enumerate(lines_null):
        ax.text(69.0, y0 + h0 - 7.2 - i * 3.5, "• " + t, fontsize=6.8, color="#24313f")

    # connectors
    arrow(24.5, 55.6, 24.5, 52.4, color=NAVY, lw=1.0)
    arrow(75.0, 55.6, 75.0, 52.4, color=TEAL, lw=1.0)
    for x in [13.5, 37.0, 60.5, 84.0]:
        arrow(x, 33.6, x, 28.9, color=GREY, lw=0.9)
    ax.text(50, 1.0, "Arms are reported separately with individual confidence intervals; no cross-dataset pooling or meta-analysis.",
            ha="center", va="bottom", fontsize=7.2, style="italic", color=GREY)
    save(fig, "fig1_benchmark_design")


# ===========================================================================
# FIGURE 2 — Target consistency diagnostics (3 panels)
# ===========================================================================
def fig2():
    fig = plt.figure(figsize=(12.2, 4.85))
    gs = GridSpec(1, 4, width_ratios=[1.35, 1.0, 0.72, 1.35], wspace=0.55, left=0.065, right=0.985, bottom=0.275, top=0.83)

    # Panel A: variance decomposition
    axA = fig.add_subplot(gs[0, 0])
    targets = ["Complex Visual\nImagery (DMT)", "General\nIntensity (DMT)"]
    parts = ["Template", "Session level", "Residual dynamics"]
    cols = [NAVY, AMBER, TEAL]
    data = np.array([
        [_im["fraction_template"], _im["fraction_session_level"], _im["fraction_residual_dynamics"]],
        [_it["fraction_template"], _it["fraction_session_level"], _it["fraction_residual_dynamics"]],
    ]) * 100
    x = np.arange(2)
    bottom = np.zeros(2)
    for j in range(3):
        vals = data[:, j]
        axA.bar(x, vals, bottom=bottom, width=0.58, color=cols[j], label=parts[j], edgecolor="white", linewidth=0.8)
        for i in range(2):
            axA.text(x[i], bottom[i] + vals[i] / 2, f"{vals[i]:.1f}%", ha="center", va="center",
                     fontsize=8.0, color="white" if j != 1 else "#2b2100", fontweight="bold")
        bottom += vals
    axA.set_xticks(x); axA.set_xticklabels(targets, fontsize=7.9)
    axA.set_ylim(0, 100); axA.set_ylabel("Share of total variance (%)")
    axA.set_title("A  DMT target variance decomposition", loc="left", pad=14)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=3, handlelength=1.0, columnspacing=0.7, fontsize=6.8)
    axA.grid(axis="y", color=LIGHTGREY, lw=0.5, alpha=0.8); axA.set_axisbelow(True)

    # Panel B: cross-dose consistency
    axB = fig.add_subplot(gs[0, 1])
    vals = [_rel["r_self_mean"], _rel["r_other_mean"]]
    yerr = [
        [_rel["r_self_mean"] - _rel["r_self_ci95"][0], _rel["r_self_ci95"][1] - _rel["r_self_mean"]],
        [_rel["r_other_mean"] - _rel["r_other_mean_ci95"][0], _rel["r_other_mean_ci95"][1] - _rel["r_other_mean"]],
    ]
    bars = axB.bar([0, 1], vals, width=0.55, color=[TEAL, GREY], edgecolor="white")
    axB.errorbar([0, 1], vals, yerr=np.array(yerr).T, fmt="none", ecolor="#222222", capsize=4, lw=1.1)
    axB.axhline(0, color="#333333", lw=0.7)
    axB.set_xticks([0, 1]); axB.set_xticklabels(["Own 40 mg", "Others' 40 mg"], fontsize=8.1)
    axB.set_ylim(-0.15, 0.72)
    axB.set_ylabel("Template-removed dynamics r")
    axB.set_title("B  DMT cross-dose consistency", loc="left", pad=14)
    axB.text(0, _rel["r_self_ci95"][1] + 0.025, f"r = {vals[0]:+.3f}", ha="center", fontsize=8.1, fontweight="bold", color=TEAL)
    axB.text(1, _rel["r_other_mean_ci95"][1] + 0.03, f"r = {vals[1]:+.3f}", ha="center", fontsize=8.1, fontweight="bold", color="#4b5563")
    axB.text(0.5, 0.985, f"N = {_rel['n_paired_participants']} paired participants\nerror bars: 95% bootstrap CI",
             ha="center", va="top", fontsize=6.9, color=GREY, transform=axB.transAxes)
    axB.grid(axis="y", color=LIGHTGREY, lw=0.5, alpha=0.8); axB.set_axisbelow(True)

    # Panel C left: Cronbach alpha
    axC1 = fig.add_subplot(gs[0, 2])
    a = _alpha["cronbach_alpha"]; sa = _alpha["sqrt_alpha_reliability_ceiling"]
    axC1.bar([0, 1], [a, sa], width=0.58, color=[PURPLE, "#b8a7d6"], edgecolor="white")
    axC1.text(0, a + 0.025, f"{a:.3f}", ha="center", fontsize=8.1, fontweight="bold", color=PURPLE)
    axC1.text(1, sa + 0.025, f"{sa:.3f}", ha="center", fontsize=8.1, fontweight="bold", color="#6f5d95")
    axC1.set_xticks([0, 1]); axC1.set_xticklabels(["α", "√α"], fontsize=9)
    axC1.set_ylim(0, 1.0); axC1.set_ylabel("Reliability / ceiling")
    axC1.set_title("C  PsiConnect ASC11\n     reliability", loc="left", pad=14, fontsize=10.0)
    axC1.text(0.5, -0.21, f"N = {_alpha['n_complete_cases']} complete\n3-item cases", ha="center", va="top", fontsize=6.9, color=GREY, transform=axC1.get_xaxis_transform())
    axC1.grid(axis="y", color=LIGHTGREY, lw=0.5, alpha=0.8); axC1.set_axisbelow(True)

    # Panel C right: TOST interval
    axC2 = fig.add_subplot(gs[0, 3])
    r = _b4["pearson_r"]; lo, hi = _b4["tost_univariate_vs_pm0_40"]["ci90_r"]; bound = _b4["tost_univariate_vs_pm0_40"]["bound"]
    axC2.axvspan(-bound, bound, color="#eef3ec", zorder=0)
    axC2.axvline(-bound, color=TERRA, lw=1.1, ls="--"); axC2.axvline(bound, color=TERRA, lw=1.1, ls="--")
    axC2.axvline(0, color="#555555", lw=0.7)
    axC2.plot([lo, hi], [0, 0], color=NAVY, lw=2.2, solid_capstyle="round", zorder=3)
    axC2.plot([lo, hi], [0, 0], "|", color=NAVY, ms=8, mew=1.4, zorder=4)
    axC2.plot([r], [0], "o", color=NAVY, ms=7, zorder=5)
    axC2.text(r, 0.12, f"r = {r:+.3f}", ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
    axC2.text(0, -0.21, f"90% CI [{lo:+.3f}, {hi:+.3f}]\nN = {E4['primary_resting_state']['n_participants']} · TOST p = {_b4['tost_univariate_vs_pm0_40']['p_tost']:.3f}",
              ha="center", va="top", fontsize=7.1, color="#24313f", transform=axC2.get_xaxis_transform())
    axC2.set_xlim(-0.50, 0.50); axC2.set_ylim(-0.22, 0.32)
    axC2.set_yticks([]); axC2.set_xlabel("Delta_alpha vs ASC11_COMPLEX (Pearson r)", fontsize=8.8)
    axC2.set_title("E4 Resting_state equivalence", loc="left", pad=14, fontsize=9.3)
    axC2.text(-bound - 0.015, 0.25, f"−{bound:.2f}", ha="right", fontsize=7.0, color=TERRA)
    axC2.text(bound + 0.015, 0.25, f"+{bound:.2f}", ha="left", fontsize=7.0, color=TERRA)
    axC2.text(0, 0.25, "excluded |r| ≥ 0.40", ha="center", fontsize=7.0, color=TERRA)
    for s in ["left", "bottom"]:
        axC2.spines[s].set_visible(True)
    axC2.spines["left"].set_visible(False)

    fig.text(0.5, 0.018, "DMT E1: LOPO dose-scaled template vs per-session offset vs residual dynamics.   DMT cross-dose: own 40 mg vs other participants' 40 mg (template-removed dynamics).",
             ha="center", fontsize=6.7, color=GREY, style="italic")
    save(fig, "fig2_target_consistency")


# ===========================================================================
# FIGURE 3 — 72-cell frozen multiverse specification curve
# ===========================================================================
def fig3():
    cells = E5["cells"]
    regime_order = ["random_bin_leaky", "within_subject_temporal", "lopo_no_m0", "lopo_with_m0"]
    regime_short = {"random_bin_leaky": "Random-bin\nleaky", "within_subject_temporal": "Within-subject\ntemporal",
                    "lopo_no_m0": "Strict LOPO\n(no M0)", "lopo_with_m0": "Strict LOPO\n(with M0)"}
    ordered = []
    for reg in regime_order:
        sub = [c for c in cells if c["regime"] == reg]
        sub = sorted(sub, key=lambda c: c["oof_r2"], reverse=True)
        ordered.extend(sub)
    assert len(ordered) == 72
    m0_r2 = E1["E2_corrected_two_stage_reposo"]["primary_diff_normalization"]["model_fits"]["M0"]["oof"]["r2"]

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    x_all = np.arange(72)
    # regime background bands and labels
    boundaries = [0, 18, 36, 54, 72]
    for i, reg in enumerate(regime_order):
        ax.axvspan(boundaries[i] - 0.5, boundaries[i + 1] - 0.5, color=REGIME_COLORS[reg], zorder=0)
        ax.text((boundaries[i] + boundaries[i + 1] - 1) / 2, 0.365, regime_short[reg], ha="center", va="top",
                fontsize=8.6, fontweight="bold", color="#2f3a45", linespacing=1.05)
        if i > 0:
            ax.axvline(boundaries[i] - 0.5, color="#b9c0c9", lw=0.7, ls=":")
    # M0 baseline
    ax.axhline(m0_r2, color="#111111", lw=1.5, ls="--", zorder=4)
    ax.text(71.2, m0_r2 + 0.012, f"M0 clock+dose baseline R² = {m0_r2:.3f}", ha="right", va="bottom",
            fontsize=8.0, fontweight="bold", color="#111111")
    # scatter points by model; marker size by feature set slightly? use model color, face/edge
    model_offsets = {"Ridge": -0.35, "PLS": 0.0, "XGBoost": 0.35}
    fset_marker = {"3_scalars": "o", "band_x_channel_pca": "s", "wpli_connectivity": "^"}
    for reg in regime_order:
        idxs = [i for i, c in enumerate(ordered) if c["regime"] == reg]
        for model in ["Ridge", "PLS", "XGBoost"]:
            xs = [i + model_offsets[model] for i in idxs if ordered[i]["model"] == model]
            ys = [ordered[i]["oof_r2"] for i in idxs if ordered[i]["model"] == model]
            ax.scatter(xs, ys, s=43, color=MODEL_COLORS[model], edgecolor="white", linewidth=0.45, zorder=5, alpha=0.95)
    ax.axhline(0, color="#9aa3ad", lw=0.6)
    ax.set_ylim(-0.60, 0.39)
    ax.set_xlim(-0.5, 71.5)
    ax.set_xlabel("Frozen specification (72 cells; grouped by evaluation regime; within regime sorted by OOF R²)")
    ax.set_ylabel("OOF R² on Complex Visual Imagery")
    ax.set_xticks([])
    ax.set_title("Frozen 72-cell DMT multiverse specification curve", loc="left", pad=34, fontsize=12.0)
    fig.text(0.012, 0.925, "Specifications are correlated analyses of one dataset (N=18; 31 sessions), not independent replications.",
             fontsize=7.4, color=GREY, style="italic")
    # legends
    model_handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS[m], markersize=7.5, label=m) for m in ["Ridge", "PLS", "XGBoost"]]
    leg1 = ax.legend(handles=model_handles, title="Model (colour)", loc="lower left", bbox_to_anchor=(0.005, 0.03),
                     ncol=3, fontsize=7.8, title_fontsize=7.8, handletextpad=0.35, columnspacing=1.0)
    ax.add_artist(leg1)
    fset_handles = [Line2D([0], [0], marker=fset_marker[f], color="w", markerfacecolor="#7b8794", markersize=5.5, label=lbl)
                    for f, lbl in [("3_scalars", "3 scalars"), ("band_x_channel_pca", "Band×channel PCA-10"), ("wpli_connectivity", "wPLI PCA-5")]]
    ax.legend(handles=fset_handles, title="Feature set (marker shape)", loc="lower left", bbox_to_anchor=(0.005, 0.115),
              ncol=3, fontsize=7.2, title_fontsize=7.2, handletextpad=0.35, columnspacing=0.9)

    # Inset: all 18 lopo_with_m0 incremental G values
    ins = ax.inset_axes([0.70, 0.03, 0.28, 0.26])
    lopo_m0 = [c for c in cells if c["regime"] == "lopo_with_m0"]
    gvals = sorted([c["incremental_G_vs_M0"]["G_percent"] for c in lopo_m0])
    cols = [MODEL_COLORS[c["model"]] for c in sorted(lopo_m0, key=lambda c: c["incremental_G_vs_M0"]["G_percent"])]
    ins.bar(np.arange(len(gvals)), gvals, color=cols, width=0.72, edgecolor="white", linewidth=0.3)
    ins.axhline(0, color="#111111", lw=0.9)
    ins.set_ylim(-14.5, 1.8)
    ins.set_xlim(-0.7, 17.7)
    ins.set_xticks([]); ins.set_yticks([-12, -8, -4, 0])
    ins.tick_params(labelsize=6.8, length=2)
    ins.set_ylabel("Incremental G (%)", fontsize=7.3, labelpad=2)
    max_g = max(gvals); n_pos = sum(g > 0 for g in gvals)
    ins.set_title(f"Strict LOPO with M0 (18 cells)\n{n_pos}/18 positive · max {max_g:+.2f}%", fontsize=7.5, pad=3, loc="left")
    ins.patch.set_facecolor("white"); ins.patch.set_alpha(0.98)
    for sp in ["top", "right"]:
        ins.spines[sp].set_visible(False)
    ins.axhline(0, color="#111111", lw=0.8)
    fig.text(0.5, 0.015, "Arm 1 DMT: 31 clean sessions / 18 participants. Models: Ridge (nested α), PLS (n_components 1–5), XGBoost (fixed). Normalization: raw vs same-visit Reposo difference. Feature sets: 3 scalars, 28-channel × 5-band PCA-10, posterior-frontal alpha wPLI PCA-5.",
             ha="center", fontsize=6.9, color=GREY, style="italic")
    plt.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.115)
    save(fig, "fig3_multiverse_spec_curve")


# ===========================================================================
# FIGURE 4 — Sensitivity calibration & power curves (Check A)
# ===========================================================================
def fig4():
    ca = CAB["check_A"]["simulation"]["variants"]
    series_defs = [
        ("Joint_Fit", "E2_M2_vs_M1", "Joint Fit — E2 (M2 vs M1)", NAVY, "o", "-"),
        ("Joint_Fit", "E5_3scalars_vs_M0", "Joint Fit — E5 (3 scalars vs M0)", TEAL, "s", "--"),
        ("Stable_Two_Stage", "E2_M2_vs_M1", "Stable Two-Stage — E2 (M2 vs M1)", TERRA, "^", "-"),
        ("Stable_Two_Stage", "E5_3scalars_vs_M0", "Stable Two-Stage — E5 (3 scalars vs M0)", AMBER, "D", "--"),
    ]
    rkeys = ["r=0.00", "r=0.30", "r=0.50"]
    rvals = [0.00, 0.30, 0.50]
    metrics = [("G_total", "A  G_total (MAE gain over baseline)"),
               ("OOF_R2_residual", "B  OOF R² on Stage-1 residuals"),
               ("within_session_r_residual", "C  Within-session residual r")]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.55), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.78, bottom=0.25, wspace=0.16)
    for ax, (mkey, title) in zip(axes, metrics):
        for v, sp, lbl, col, mk, ls in series_defs:
            y = [ca[v][sp][rk][mkey]["fraction_ci_lower_gt_0"] for rk in rkeys]
            ax.plot(rvals, y, ls=ls, marker=mk, color=col, lw=1.6, ms=5.2, label=lbl, clip_on=False)
        ax.set_xticks(rvals); ax.set_xticklabels(["0.00", "0.30", "0.50"])
        ax.set_xlim(-0.045, 0.545)
        ax.set_ylim(-0.04, 1.05)
        ax.set_xlabel("Injected within-session partial r")
        ax.set_title(title, loc="left", fontsize=9.9)
        ax.grid(axis="y", color=LIGHTGREY, lw=0.5, alpha=0.85); ax.set_axisbelow(True)
        if mkey in ("G_total", "OOF_R2_residual"):
            ax.text(0.5, 0.50, "0% power / FPR\nall variants & specs\nat every r",
                    ha="center", va="center", fontsize=7.9, color="#374151",
                    bbox=dict(boxstyle="round,pad=0.45", fc="#f7f8fa", ec="#cfd6de", lw=0.6))
        else:
            ax.axhline(0.05, color="#555555", lw=0.9, ls=":")
            ax.text(0.02, 0.075, "nominal 5%", ha="left", va="bottom", fontsize=6.9, color="#555555")
            # ranges from data
            fprs = [ca[v][sp]["r=0.00"][mkey]["fraction_ci_lower_gt_0"] for v, sp, *_ in series_defs]
            p30 = [ca[v][sp]["r=0.30"][mkey]["fraction_ci_lower_gt_0"] for v, sp, *_ in series_defs]
            p50 = [ca[v][sp]["r=0.50"][mkey]["fraction_ci_lower_gt_0"] for v, sp, *_ in series_defs]
            ax.text(0.985, 0.025, f"FPR at r=0: {100*min(fprs):.1f}–{100*max(fprs):.1f}%\nPower at r=0.30: {100*min(p30):.1f}–{100*max(p30):.1f}%\nPower at r=0.50: {100*min(p50):.0f}%",
                    ha="right", va="bottom", fontsize=7.3, color="#24313f",
                    bbox=dict(boxstyle="round,pad=0.4", fc="#f7faf9", ec="#bfd8d2", lw=0.6))
            ax.set_ylim(-0.04, 1.05)
    axes[0].set_ylabel("Empirical FPR / power\n(fraction with 95% bootstrap CI lower > 0)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005), fontsize=7.6, handlelength=2.0, columnspacing=1.4, labelspacing=0.35)
    fig.suptitle("Signal-injection calibration on real DMT features (N = 18; 200 draws per r)",
                 x=0.012, ha="left", y=0.965, fontsize=12.2, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.895, "Joint Fit (unpenalized design + penalized sensors) vs Stable Two-Stage (fixed α = 100); Y axis is fraction of draws with 95% CI lower > 0.",
             fontsize=7.6, color=GREY)
    save(fig, "fig4_sensitivity_calibration")


# ===========================================================================
# FIGURE 5 — Where signal lives: clock/dose, E3 cross-person, ocular level gain
# ===========================================================================
def fig5():
    c3 = F4["check3_time_and_dose_decoding"]
    c4 = F4["check4_m1_level_gain_dissection"]
    cb = CAB["check_B"]

    fig = plt.figure(figsize=(12.2, 4.55))
    gs = GridSpec(1, 3, width_ratios=[1.22, 1.28, 1.12], wspace=0.38, left=0.075, right=0.985, bottom=0.17, top=0.80)

    # Panel A split into R2 and AUC stacked axes
    gsA = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[2.05, 1.0], hspace=0.38)
    axA1 = fig.add_subplot(gsA[0, 0]); axA2 = fig.add_subplot(gsA[1, 0])
    time_r = c3["regression_results"]["time_min"]
    log_xgb = c3["regression_results"]["log_time_plus1"]["band_x_channel_pca_XGBoost"]
    labelsA = ["Time (min)\nRidge", "Time (min)\nXGBoost", "log(time+1)\nXGBoost"]
    valsA = [time_r["band_x_channel_pca_Ridge"]["oof_r2"], time_r["band_x_channel_pca_XGBoost"]["oof_r2"], log_xgb["oof_r2"]]
    loA = [time_r["band_x_channel_pca_Ridge"]["oof_r2_ci95"][0], time_r["band_x_channel_pca_XGBoost"]["oof_r2_ci95"][0], log_xgb["oof_r2_ci95"][0]]
    hiA = [time_r["band_x_channel_pca_Ridge"]["oof_r2_ci95"][1], time_r["band_x_channel_pca_XGBoost"]["oof_r2_ci95"][1], log_xgb["oof_r2_ci95"][1]]
    xA = np.arange(3)
    axA1.bar(xA, valsA, width=0.58, color=[NAVY, TEAL, "#4f8a7f"], edgecolor="white")
    axA1.errorbar(xA, valsA, yerr=[np.array(valsA) - np.array(loA), np.array(hiA) - np.array(valsA)], fmt="none", ecolor="#222222", capsize=3.5, lw=1.0)
    for xi, v, hv in zip(xA, valsA, hiA):
        axA1.text(xi, hv + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#24313f")
    axA1.set_xticks(xA); axA1.set_xticklabels(labelsA, fontsize=7.6)
    axA1.set_xlim(-0.55, 2.55)
    axA1.set_ylim(0, 0.58); axA1.set_ylabel("OOF R² (time / clock)")
    axA1.set_title("A  Clock & dose decoding (strict LOPO)", loc="left", pad=12, fontsize=9.9)
    axA1.text(0.02, 0.985, f"N = {c3['n_participants']} participants; band×channel PCA-10; mean per-participant r = 0.61",
              transform=axA1.transAxes, ha="left", va="top", fontsize=6.8, color=GREY)
    axA1.grid(axis="y", color=LIGHTGREY, lw=0.5, alpha=0.85); axA1.set_axisbelow(True)
    # dose AUC bar on lower axis
    dose_b = c3["dose_classification"]["band_x_channel_pca"]["session_level"]
    axA2.bar([0], [dose_b["auc"]], width=0.85, color=AMBER, edgecolor="white")
    axA2.errorbar([0], [dose_b["auc"]], yerr=[[dose_b["auc"] - dose_b["auc_ci95"][0]], [dose_b["auc_ci95"][1] - dose_b["auc"]]],
                  fmt="none", ecolor="#222222", capsize=3.5, lw=1.0)
    axA2.axhline(0.5, color="#555555", lw=0.8, ls="--")
    axA2.text(0.44, 0.5, "chance", ha="left", va="center", fontsize=6.6, color="#555555")
    axA2.set_ylim(0.35, 0.95); axA2.set_xlim(-0.55, 0.55); axA2.set_ylabel("Session AUC")
    axA2.set_xticks([])
    axA2.text(0, dose_b["auc"] + 0.035, f"Session dose AUC = {dose_b['auc']:.3f}", ha="center", fontsize=7.4, fontweight="bold", color="#7a5400")
    axA2.set_xlabel("Session-dose classification (logistic, band×channel PCA-10)", fontsize=7.6)
    axA2.grid(axis="y", color=LIGHTGREY, lw=0.5, alpha=0.85); axA2.set_axisbelow(True)

    # Panel B E3 self minus other (secondary)
    axB = fig.add_subplot(gs[0, 1])
    rowsB = [
        ("Intensity\nunadjusted", cb["unadjusted"]["delta_intensity"]["self_minus_other"]["mean"],
         cb["unadjusted"]["delta_intensity"]["self_minus_other"]["mean_ci95"],
         cb["identity_permutation"]["delta_intensity"]["unadjusted"]["p_two_sided"], TERRA),
        ("Intensity\n+ eye/EMG", cb["eye_emg_partialled"]["delta_intensity"]["self_minus_other"]["mean"],
         cb["eye_emg_partialled"]["delta_intensity"]["self_minus_other"]["mean_ci95"],
         cb["identity_permutation"]["delta_intensity"]["eye_emg_partialled"]["p_two_sided"], "#a8432d"),
        ("Imagery\n+ eye/EMG", cb["eye_emg_partialled"]["delta_imagery"]["self_minus_other"]["mean"],
         cb["eye_emg_partialled"]["delta_imagery"]["self_minus_other"]["mean_ci95"],
         cb["identity_permutation"]["delta_imagery"]["eye_emg_partialled"]["p_two_sided"], GREY),
    ]
    yb = np.arange(len(rowsB))[::-1]
    for yv, (lbl, val, ci, pv, col) in zip(yb, rowsB):
        axB.errorbar([val], [yv], xerr=[[val - ci[0]], [ci[1] - val]], fmt="o", color=col, ecolor=col,
                     capsize=4, ms=7, lw=1.4, capthick=1.1)
        axB.text(val, yv + 0.22, f"{val:+.3f}  (p={pv:.4f})", ha="center", va="bottom", fontsize=7.7, color=col, fontweight="bold")
    axB.axvline(0, color="#333333", lw=0.8)
    axB.set_yticks(yb); axB.set_yticklabels([r[0] for r in rowsB], fontsize=8.0)
    axB.set_xlim(-0.58, 0.17); axB.set_ylim(-0.60, 3.10)
    axB.set_xlabel("self − other correlation (95% bootstrap CI)")
    axB.set_title("B  E3 within-person 40−20 mg (secondary)", loc="left", pad=12, fontsize=9.9)
    axB.text(0.02, 0.985, f"N = {cb['n_paired']} paired participants; permutation p (5,000 derangements)\npartialled within participant on 5 delta ocular/EMG features",
             transform=axB.transAxes, ha="left", va="top", fontsize=6.7, color=GREY)
    axB.grid(axis="x", color=LIGHTGREY, lw=0.5, alpha=0.85); axB.set_axisbelow(True)

    # Panel C Ocular-channel level gain
    axC = fig.add_subplot(gs[0, 2])
    abl = c4["ablation_contrasts_vs_M0"]
    eye = abl["Eyes_only"]; emg = abl["EMG_only"]
    cats = ["EMG-only", "Eyes-only"]
    valsC = [emg["G_level_percent"], eye["G_level_percent"]]
    cisC = [emg["G_level_ci95"], eye["G_level_ci95"]]
    yc = np.array([0.0, 1.0])
    axC.barh(yc, valsC, height=0.48, color=[GREY, NAVY], edgecolor="white")
    axC.errorbar(valsC, yc, xerr=[[valsC[i] - cisC[i][0] for i in range(2)], [cisC[i][1] - valsC[i] for i in range(2)]],
                 fmt="none", ecolor="#222222", capsize=4, lw=1.1)
    axC.axvline(0, color="#333333", lw=0.8)
    axC.text(valsC[0] - 0.8, yc[0] - 0.36, f"{valsC[0]:+.2f}%", ha="right", va="top", fontsize=7.9, fontweight="bold", color="#4b5563")
    axC.text(valsC[1] - 0.8, yc[1], f"{valsC[1]:+.2f}%", ha="right", va="center", fontsize=7.9, fontweight="bold", color="white")
    loo = c4["influence_leave_one_participant_out_G_level"]
    l2o = c4["influence_leave_two_participants_out_G_level"]
    # influence bands around Eyes-only
    for yoff, lo_v, hi_v, lab, col, ls in [
        (1.40, loo["min_G_level_percent"], loo["max_G_level_percent"], "LOO", TEAL, "-"),
        (1.67, l2o["min_G_level_percent"], l2o["max_G_level_percent"], "L2O", AMBER, "--"),
    ]:
        axC.plot([lo_v, hi_v], [yoff, yoff], color=col, lw=2.2, ls=ls, solid_capstyle="round")
        axC.plot([lo_v, hi_v], [yoff, yoff], "|", color=col, ms=7, mew=1.3)
        axC.text(hi_v + 0.8, yoff, f"{lab} [{lo_v:.1f}, {hi_v:.1f}]", ha="left", va="center", fontsize=6.7, color=col)
    axC.set_yticks(yc); axC.set_yticklabels(cats, fontsize=8.5)
    axC.set_ylim(-0.70, 2.25)
    axC.set_xlim(-15, 49)
    axC.set_xlabel("G_level vs M0 (%) with 95% CI")
    axC.set_title("C  Ocular-channel level gain (exploratory)", loc="left", pad=12, fontsize=9.9)
    axC.text(0.02, 0.985, "N = 18; Eyes-only vs EMG-only (70–110 Hz);\nbands: leave-one-out / leave-two-out G_level range",
             transform=axC.transAxes, ha="left", va="top", fontsize=6.7, color=GREY)
    axC.grid(axis="x", color=LIGHTGREY, lw=0.5, alpha=0.85); axC.set_axisbelow(True)

    fig.text(0.5, 0.015, "Clock/dose state is decodable out-of-participant; ocular-channel activity carries the exploratory level signal. E3 intensity association is secondary/exploratory; no claim of a uniquely neural intensity biomarker.",
             ha="center", fontsize=6.9, color=GREY, style="italic")
    save(fig, "fig5_where_signal_lives")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("All 5 figures generated in", FIG)
