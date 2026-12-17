# psyeeg-bench

**Interactive Visual Publication & Figures:** [https://psyeeg-bench.vercel.app](https://psyeeg-bench.vercel.app)

A leakage-aware, sensitivity-calibrated benchmarking toolkit for evaluating whether scalp EEG predicts psychedelic experience beyond the experimental clock, dose, and physiological/ocular signals—accompanying the benchmark study *"Scalp EEG Decodes the Psychedelic Timecourse but Adds No Detectable Visual-Imagery Information Beyond Time and Dose"* ([manuscript](paper/manuscript_draft.md)).

### Headline Benchmark Results (Zenodo 23111171 DMT N=18 & OpenNeuro ds006110 Psilocybin N=53)
- **Clock + dose baseline (`M0`, zero EEG):** Out-of-participant `R² = 0.280` (`MAE = 2.117`). Even deliberately leaky random-bin EEG decoders reach at most `R² = 0.343`.
- **Strict LOPO over `M0` (72-cell frozen multiverse):** `0/18` correlated specifications improve MAE beyond clock + dose (within-session posterior-alpha partial `r = -0.066`, 95% CI `[-0.281, +0.150]`).
- **Metric sensitivity finding:** Signal-injection simulations (`r = 0, 0.30, 0.50`, 200 draws) show total relative-MAE (`G_total`) and residual `OOF R²` have `0%` power even at `r = 0.50` at `N=18`, whereas within-session residual `r` is calibrated (`FPR 1.5–4.5%`) with `73.5–98.5%` power at `r = 0.30`.
- **EEG decodes elapsed time:** Under strict LOPO, resting-state-normalized EEG predicts elapsed recording time (`R² = 0.305`, mean `r = 0.608`, log-time `R² = 0.352`; session dose `AUC = 0.679`).
- **Complementary psilocybin arm (PsiConnect eyes-closed rest, `ses-02 − ses-01`, `N=53`):** `Δalpha` vs. 11D-ASC Complex Imagery `r = +0.017` (`p = 0.904`), excluding `|r| ≥ 0.40` (`TOST p = 0.002`) despite subscale consistency `α = 0.663` (`√α = 0.815`).
- **Secondary & exploratory signals (DMT):** Within-person `40−20 mg` `Δalpha–ΔIntensity` survives cross-person null and ocular+EMG partialling (`self−other = -0.263`, 5,000-derangement `p = 0.0004`, `N=13`; pharmacodynamics cannot be separated from experience); exploratory ocular-channel activity relative to rest improves session-level imagery prediction (`+17.13%`, `95% CI [+5.29%, +29.80%]`, `14/18` positive; `70–110 Hz` EMG `-0.99%`).

The package encodes the methodological guardrails from the two-dataset benchmark:

- **Person-disjoint evaluation** (`LeakGuard` raises on participant overlap unless `allow_leaky=True`).
- **Clock+dose baselines** (`UnpenalizedClockBaseline`), **two-stage residual models** (`TwoStageResidualRegressor`), and **joint unpenalized-design / penalized-sensor models** (`JointUnpenalizedDesignRidge`).
- **Reposo / ses-01 baseline normalization** and dynamic EEG/ocular features (`features.py`).
- **Equal-weighted metrics**: `G_total`, `G_level`, `G_dynamics`, OOF R², within-session residual r, participant-cluster bootstrap CIs, TOST (`metrics.py`).
- **Target consistency diagnostics**: variance decomposition, self-vs-other cross-session consistency, Cronbach's alpha (`ceilings.py`).
- **Null modules**: IAAFT spectrum-matched surrogates (≥199 default), whole-person permutations, 5,000-derangement identity permutations (`nulls.py`).
- **AR(1) signal-injection sensitivity / r=0 FPR calibrator** (`power.py`).
- **Frozen YAML multiverse runner** with SHA-256 spec hash (`multiverse.py`, `configs/`).

## Install

```bash
pip install psyeeg-bench
# or from this repository:
pip install -e .
# development / tests:
pip install -e ".[test]"
```

Python ≥ 3.10. Dependencies: `numpy`, `scipy`, `scikit-learn`, `mne`, `pyyaml`.

## Quickstart

```python
import numpy as np
from psyeeg_bench.splits import LeakGuard, LOPOSplitter
from psyeeg_bench.baselines import UnpenalizedClockBaseline, TwoStageResidualRegressor, JointUnpenalizedDesignRidge
from psyeeg_bench.metrics import G_total, G_level, G_dynamics, participant_cluster_bootstrap_g, tost_correlation
from psyeeg_bench.nulls import iaaft_surrogates, identity_permutation_test
from psyeeg_bench.multiverse import load_spec, expand_grid, spec_sha256

guard = LeakGuard()
parts = np.array(["p1", "p1", "p2", "p2"])
guard.check(parts, train_idx=[0, 1], test_idx=[2, 3])  # passes
# guard.check(parts, train_idx=[0, 2], test_idx=[1, 3])  # raises ValueError

# Clock + dose baseline and two-stage residual model
# time, visit_order, dose, X_sensor, y: one row per 30-s bin
# model = TwoStageResidualRegressor(alpha=100.0).fit(time, visit_order, dose, X_sensor, y, groups=parts)
# pred = model.predict(time, visit_order, dose, X_sensor)

# Target consistency ceiling
from psyeeg_bench.ceilings import cronbach_alpha
alpha = cronbach_alpha(np.array([[30, 65, 96], [1, 1, 88], [10, 40, 80]], dtype=float))

# Identity permutation null on a 13x13 correlation matrix
# res = identity_permutation_test(corr_matrix, n_permutations=5000, seed=20261217)
# surrogates = iaaft_surrogates(x, n_surrogates=199, seed=42)

# Frozen multiverse spec
spec = load_spec("configs/dmt_multiverse_frozen.yaml")
print(len(expand_grid(spec)), spec_sha256(spec))  # 72 cells + stable SHA-256
```

## Data attribution and no raw-data redistribution

This package contains **code, configurations, and documentation only**. It does **not** redistribute any raw EEG or questionnaire data.

- **DMT dataset (Arm 1):** Open Multimodal DMT Dataset, Zenodo record `23111171`, licensed **CC BY 4.0** (`https://doi.org/10.5281/zenodo.23111171`). Please cite the dataset authors and follow the CC BY 4.0 attribution requirements.
- **PsiConnect dataset (Arm 2):** OpenNeuro `ds006110` (v1.2.2, `doi:10.18112/openneuro.ds006110.v1.2.2`), licensed **CC0**. Please cite Novelli et al. (2026, *Scientific Data*) and Stoliker et al. (2026, *Nature*) as requested by the dataset README.
- Users are responsible for obtaining the data directly from Zenodo/OpenNeuro under those licenses.

## Reporting discipline

See [`REPORTING.md`](REPORTING.md) for the mandatory reporting checklist (clock+dose baseline, person-disjoint splits, target consistency, physiological controls, sensitivity/FPR calibration, and leakage-regime disclosure).

## License

MIT (code and documentation in this package). Dataset licences remain CC BY 4.0 (Zenodo 23111171) and CC0 (OpenNeuro ds006110).
