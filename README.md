# psyeeg-bench

### *Scalp EEG Decodes the Psychedelic Timecourse but Adds No Detectable Visual-Imagery Information Beyond Time and Dose*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25340618.svg)](https://doi.org/10.5281/zenodo.25340618)
[![Live Visual Publication](https://img.shields.io/badge/Visual%20Publication-psyeeg--bench.vercel.app-0d9488?style=flat-square)](https://psyeeg-bench.vercel.app)
[![Manuscript](https://img.shields.io/badge/Manuscript-Draft%20(Markdown)-2563eb?style=flat-square)](paper/manuscript_draft.md)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776ab?style=flat-square)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-4b5563?style=flat-square)](#license)

A **leakage-aware, sensitivity-calibrated benchmarking toolkit** for evaluating out-of-participant scalp EEG prediction of psychedelic subjective experience beyond elapsed time, dose, resting-state offsets, and peripheral physiological signals.

> **Interactive Visual Summary & Animated Figures:** [https://psyeeg-bench.vercel.app](https://psyeeg-bench.vercel.app)

---

## Overview & Benchmark Architecture

Machine learning models trained on scalp EEG frequently report strong tracking of acute psychedelic experiences, yet evaluations rarely control simultaneously for (1) the shared pharmacological timecourse ("the clock"), (2) between-person anatomical/resting-state power offsets, (3) ocular and high-frequency muscle co-variation, and (4) small-sample metric sensitivity.

`psyeeg-bench` extends prior demonstrations of participant-level leakage in translational EEG (Brookshire et al., 2024, *Frontiers in Neuroscience*) to psychedelic neuroscience, evaluating **three open human cohorts (105 analytical participant entries; Arm 1 and Arm 3 share investigators and participant independence across them is unconfirmed)** under strict participant-disjoint validation:
- **Arm 1 — Time-Resolved DMT** (Zenodo `23111171`, CC BY 4.0): $N = 18$ participants, 31 audited sessions (1,240 thirty-second bins; 13 paired 20/40 mg visits) after excluding 2 sessions with 140–220 s clock discontinuities (`s05_ses1`, `s07_ses2`) and 3 unverified auxiliary-label sessions (`s01–s03_ses1`).
- **Arm 2 — Session-Level Psilocybin** (PsiConnect, OpenNeuro `ds006110`, CC0): $N = 53$ participants with paired drug-free (`ses-01`) and acute 19 mg psilocybin (`ses-02`) eyes-closed `Resting_state` EEG (excluding eyes-open `Video`), predicting frozen 11D-ASC Complex Imagery (`ASC11_COMPLEX`) from one feature vector per participant.
- **Arm 3 — Naturalistic Inhaled DMT** (NEMAR `nm001094` / Zenodo `3992359`, CC BY 4.0): $N = 34$ paired DMT and eyes-closed rest participants (24-ch BioSemi 500 Hz; `EOGChannelCount == 0`, so EEG-only + `T7`/`T8` 70–110 Hz EMG proxy, not EOG-controlled), predicting frozen `5D_ComplexImagery` strictly standalone.

![Figure 1 — Two-arm leakage-aware benchmark architecture](paper/figures/fig1_benchmark_design.png)

---

## Key Benchmark Results

### 1. The Clock Dominates: 72-Cell Frozen DMT Multiverse

Without any EEG data, an unpenalized design baseline using elapsed time, dose, and visit order (**`M0`**) achieves out-of-participant **$R^2 = 0.280$** ($\text{MAE} = 2.117$). Across a prospectively frozen 72-cell grid (4 evaluation regimes $\times$ 2 normalizations $\times$ 3 feature sets $\times$ 3 models: Ridge, PLS, XGBoost; correlated specifications on one dataset):

| Evaluation Regime | OOF $R^2$ Median | OOF $R^2$ 95th Pct (Max) | OOF MAE Median | Incremental Gain $G$ vs. `M0` |
|---|---:|---:|---:|---|
| `random_bin_leaky` *(deliberately leaky)* | `+0.067` | `+0.330` (`+0.343`) | `2.569` | — |
| `within_subject_temporal` | `-0.039` | `+0.199` | `2.731` | — |
| `lopo_no_m0` *(unseen people, no clock)* | `-0.064` | `+0.042` (`+0.051`) | `2.760` | — |
| `lopo_with_m0` *(unseen people over `M0`)* | `+0.232` | `+0.275` | `2.197` | **Median `-3.74%`, Max `-1.36%` (`0/18` positive)** |

*Even deliberately leaky random-bin EEG decoders barely exceed the zero-EEG clock+dose baseline (`0.280`). Under strict out-of-participant evaluation over `M0`, 0 of 18 correlated specifications improve MAE (within-session posterior-alpha partial $r = -0.066$, 95% CI $[-0.281, +0.150]$).*

![Figure 3 — Frozen 72-cell DMT multiverse specification curve](paper/figures/fig3_multiverse_spec_curve.png)

---

### 2. Metric Sensitivity & False-Positive Calibration (Simulated Signal Injection)

Signal-injection simulations on the real DMT feature matrices ($N = 18$, 200 Monte Carlo draws per effect size at $r = 0.00, 0.30, 0.50$) expose a major methodological pitfall:

| Pipeline Variant | Metric | FPR ($r = 0.00$) | Power ($r = 0.30$) | Power ($r = 0.50$) |
|---|---|---:|---:|---:|
| **Joint Fit** *(unpenalized clock + penalized sensors)* | `G_total` (relative MAE) | `0.0%` | **`0.0%`** | **`0.0%`** |
| **Joint Fit** | `OOF R²` (Stage-1 residuals) | `0.0%` | **`0.0%`** | **`0.0%`** |
| **Joint Fit** (E2 / E5) | **Within-session residual $r$** | **`2.0%` / `4.5%`** | **`82.0%` / `98.5%`** | **`100.0%` / `100.0%`** |
| **Stable Two-Stage** *(fixed $\alpha = 100$)* | `G_total` & `OOF R²` | `0.0%` | **`0.0%`** | **`0.0%`** |
| **Stable Two-Stage** (E2 / E5) | **Within-session residual $r$** | **`4.0%` / `1.5%`** | **`73.5%` / `97.0%`** | **`100.0%` / `100.0%`** |

*Because session-level offsets overwhelm incremental MAE at $N = 18$, `G_total` and residual `OOF R²` have 0% power even at $r = 0.50$. Within-session residual correlation is cleanly calibrated and well powered—making the observed null ($r = -0.066$) informative against moderate-to-large linear effects ($r \ge 0.30$).*

![Figure 4 — Signal-injection sensitivity and false-positive calibration](paper/figures/fig4_sensitivity_calibration.png)

---

### 3. Target Consistency & Complementary Psilocybin Bounds (PsiConnect, $N = 53$)

| Cohort / Analysis | Target | Key Estimate | 95% CI / Bounds | Interpretation |
|---|---|---|---|---|
| **DMT E1** ($N = 18$, 31 sessions) | Complex Visual Imagery | Template `27.3%` / Level `44.2%` / Dynamics `28.5%` | Cross-dose self $r = +0.211$ `[-0.084, +0.487]` | Weak dynamic consistency ($\text{ICC} = 0.188$) |
| **PsiConnect E4** ($N = 53$, `Resting_state`) | `ASC11_COMPLEX` ($\alpha = 0.663$, $\sqrt{\alpha} = 0.815$) | $\Delta\text{alpha}$ $r = +0.017$ ($p = 0.904$) | 90% TOST CI `[-0.212, +0.245]` | **Excludes $\|r\| \ge 0.40$** (TOST $p = 0.002$) |
| **PsiConnect E4** ($N = 53$, `Resting_state`) | `ASC11_COMPLEX` | $\Delta\text{slope}$ $r = +0.178$ ($p = 0.203$) | 90% TOST CI `[-0.053, +0.391]` | Excludes $\|r\| \ge 0.40$ (TOST $p = 0.042$) |
| **PsiConnect E4** ($N = 54$, `Music` / `Meditation`) | `ASC11_COMPLEX` | $\Delta\text{alpha}$ $r = +0.072$ / $-0.006$ | — | Both exclude $\|r\| \ge 0.40$ |
| **Arm 3 — Inhaled DMT** (`nm001094`, $N = 34$, no EOG) | `5D_ComplexImagery` | State `DMT vs. Rest` **$\text{AUC} = 0.858$** (`[0.782, 0.928]`); $\Delta\text{alpha}$ $r = -0.033$ ($p = 0.854$) | Fisher-$z$ TOST $p = 0.015$, 90% CI `[-0.317, +0.257]` | Excludes $\|r\| \ge 0.40$ for $\Delta\alpha$; $\Delta\text{PE}$ ($r = -0.286$, $p = 0.101$) & $\Delta\text{slope}$ ($r = +0.227$) inconclusive; LOPO Ridge $G = -2.75\%$ (8% power at $r = 0.30$) |

![Figure 2 — Target consistency diagnostics and PsiConnect exclusion bounds](paper/figures/fig2_target_consistency.png)

---

### 4. Where Signal Actually Lives

| Finding | Cohort & Status | Metric & Uncertainty | Caveat |
|---|---|---|---|
| **EEG $\to$ Elapsed Recording Time** | DMT ($N = 18$, LOPO) | XGBoost $R^2 = 0.305$ `[0.181, 0.421]`, mean $r = 0.606$; log-time $R^2 = 0.352$ | Rules out broken/uninformative EEG features |
| **EEG $\to$ Session Dose (40 vs. 20 mg)** | DMT ($N = 18$, LOPO) | Session $\text{AUC} = 0.679$ `[0.542, 0.820]`, bal. acc. `0.610` `[0.500, 0.732]` | Modest dose discrimination |
| **Within-Person $40 - 20$ mg $\Delta\alpha \times \Delta\text{Intensity}$** | DMT ($N = 13$ paired, **secondary**) | Eye+EMG-controlled $\text{self}-\text{other} = -0.263$ `[-0.463, -0.051]`, 5,000-derangement $p = 0.0004$ | Cannot separate individual pharmacodynamics from experience; imagery null ($p = 0.111$); specificity unproven ($p = 0.497$) |
| **Ocular Channel Activity $\to$ Imagery Level** | DMT ($N = 18$, **exploratory**) | `Eyes_only` $G_{\text{level}} = +17.13\%$ `[+5.29%, +29.80%]` (`14/18` positive); `70–110 Hz EMG` $= -0.99\%$ | Combined `M1` survives all LOO (`+12.7%` to `+20.6%`) and L2O (`+10.5%` to `+23.1%`) exclusions; cannot separate imagery-linked eye activity, arousal, and rating style |

![Figure 5 — Out-of-participant time decoding, within-person intensity coupling, and exploratory ocular level gain](paper/figures/fig5_where_signal_lives.png)

---

## Package Modules

```text
psyeeg-bench/
├── psyeeg_bench/
│   ├── splits.py        # LOPO & grouped splitters + LeakGuard (raises on participant overlap)
│   ├── baselines.py     # UnpenalizedClockBaseline, TwoStageResidualRegressor, JointUnpenalizedDesignRidge
│   ├── features.py      # Posterior alpha, permutation entropy, 1/f slope, 70–110 Hz EMG, ocular & baseline norm
│   ├── metrics.py       # Equal-weighted G_total/G_level/G_dynamics, OOF R², residual r, bootstrap CIs, TOST
│   ├── ceilings.py      # Variance decomposition, cross-session self-vs-other consistency, Cronbach's alpha
│   ├── nulls.py         # Whole-person permutation, 5,000-derangement identity test, IAAFT surrogates (≥199)
│   ├── power.py         # AR(1) signal-injection sensitivity & r=0 FPR calibrator
│   └── multiverse.py    # Frozen YAML multiverse runner with SHA-256 specification hashing
├── configs/
│   ├── dmt_multiverse_frozen.yaml
│   └── exclusions.yaml  # Audited recording exclusions (clock discontinuities & unverified channels)
├── paper/
│   ├── manuscript_draft.md
│   ├── generate_figures.py
│   └── figures/         # 300 DPI publication figures (fig1–fig5)
├── tests/
│   └── test_psyeeg_bench.py
├── REPORTING.md         # Mandatory reporting checklist for psychedelic EEG decoding studies
└── pyproject.toml
```

---

## Installation

Python $\ge 3.10$. Core dependencies: `numpy`, `scipy`, `scikit-learn`, `mne`, `pyyaml`.

```bash
git clone https://github.com/thegreatLUCY/psyeeg-bench.git
cd psyeeg-bench
pip install -e ".[test]"
pytest
```

## Quickstart

```python
import numpy as np
from psyeeg_bench.splits import LeakGuard
from psyeeg_bench.baselines import TwoStageResidualRegressor, JointUnpenalizedDesignRidge
from psyeeg_bench.metrics import G_total, G_level, G_dynamics, tost_correlation
from psyeeg_bench.nulls import iaaft_surrogates, identity_permutation_test
from psyeeg_bench.multiverse import load_spec, expand_grid, spec_sha256

# 1. Enforce participant-disjoint splits
guard = LeakGuard()
participants = np.array(["p1", "p1", "p2", "p2"])
guard.check(participants, train_idx=[0, 1], test_idx=[2, 3])  # passes
# guard.check(participants, train_idx=[0, 2], test_idx=[1, 3])  # raises ValueError

# 2. Verify frozen 72-cell multiverse specification hash
spec = load_spec("configs/dmt_multiverse_frozen.yaml")
print(f"{len(expand_grid(spec))} cells | sha256={spec_sha256(spec)[:12]}")
```

---

## Mandatory Reporting Discipline

See [`REPORTING.md`](REPORTING.md) for the minimum reporting standards enforced by this benchmark:
1. Report an unpenalized experimental-design baseline (`clock + dose`).
2. Enforce participant-disjoint evaluation (`LeakGuard`).
3. Decompose prediction accuracy into session-level offset vs. within-session dynamics.
4. Control for ocular channels and high-frequency (`70–110 Hz`) temporal EMG.
5. Report $r = 0$ false-positive rates and signal-injection sensitivity curves alongside any null or positive claim.

---

## Data Attribution & Privacy

This repository contains **code, configurations, aggregate results, and documentation only**. It does **not** redistribute any raw human EEG recordings or individual questionnaire files.

- **DMT Dataset (Arm 1):** Open Multimodal DMT Dataset, Zenodo record [`23111171`](https://doi.org/10.5281/zenodo.23111171) (CC BY 4.0; NEMAR `nm001091`).
- **PsiConnect Dataset (Arm 2):** OpenNeuro [`ds006110`](https://doi.org/10.18112/openneuro.ds006110.v1.2.2) v1.2.2 (CC0). Please cite Novelli et al. (2026, *Scientific Data*) and Stoliker et al. (2026, *Nature*) per the dataset README.
- **Inhaled DMT in Natural Settings (Arm 3):** NEMAR [`nm001094`](https://nemar.org/dataset/nm001094) v1.0.0 / Zenodo [`3992359`](https://doi.org/10.5281/zenodo.3992359) (CC BY 4.0). Shares investigators with Arm 1; participant independence across the two DMT releases is unconfirmed.
- **Methodological foundation:** Brookshire et al. (2024), *Data leakage in deep learning studies of translational EEG*, *Frontiers in Neuroscience*, 18, 1373515 (`10.3389/fnins.2024.1373515`).

---

## License

MIT License (code, figures, and documentation in this repository). Underlying open datasets retain their respective CC BY 4.0 and CC0 licenses.
