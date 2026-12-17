# psyeeg-bench — Mandatory Reporting Checklist

Use this checklist when reporting a study that asks whether scalp EEG predicts psychedelic experience (or any subjective state) beyond experimental timing and dose.

## 1. Clock + dose baseline
- [ ] Report an **unpenalized clock+dose baseline** (e.g., cubic spline time × dose + visit order) fitted strictly inside training folds.
- [ ] State explicitly whether design terms are unpenalized and whether the model is **two-stage** (M0 then residual Ridge) or **jointly fitted** with unpenalized design and penalized sensors.
- [ ] Report the baseline's own out-of-fold R² and MAE, not only incremental gains.
- [ ] Never report a model's raw predictive performance without the clock+dose baseline alongside it.

## 2. Person-disjoint splits
- [ ] Use **Leave-One-Participant-Out (LOPO)** or grouped cross-validation with participant groups for all primary claims; keep all visits/sessions of a participant together.
- [ ] Tune all hyperparameters in a **nested participant-grouped** inner loop; preprocess (scaling, PCA, feature selection) inside every fold.
- [ ] Run `LeakGuard` on every train/test split; if a leaky regime is shown for illustration, label it **deliberately leaky** and never present it as validation.
- [ ] Report chosen hyperparameter distributions across outer folds, not just a median.

## 3. Target consistency / ceiling
- [ ] Decompose the target into shared template, per-session level, and residual dynamics, with exact variance fractions summing to 1.
- [ ] Report **self-vs-other cross-session consistency** for individual dynamics (including 95% participant-bootstrap CI and ICC where applicable).
- [ ] Report internal-consistency reliability (Cronbach's α / split-half) and the √reliability ceiling; match `N` across denominators (e.g., complete-item N vs scored N).
- [ ] Report a matched positive control at the same analytical N (e.g., r = 0.30 synthetic feature on the exact N=53 sample used in the analysis).

## 4. Physiological controls
- [ ] Include ocular channels (VEOG/HEOG or R_EYE/L_EYE: log variance, 1–10 Hz power, blink/saccade proxy) and a temporal EMG proxy in **70–110 Hz** after line-harmonic notches at 50 and 100 Hz.
- [ ] Normalize sensor/EEG features against a **same-visit baseline** (Reposo rest or ses-01) and report difference and z-score sensitivity.
- [ ] Ablate ocular-only vs EMG-only vs combined; label any level-only gain as **exploratory ocular-channel activity**, not a neural or imagery mechanism.
- [ ] Do not describe ocular features as “saccades/artifact” in the abstract; use neutral “ocular channel activity”.

## 5. Sensitivity / FPR calibration
- [ ] Include an **r = 0.00 (zero-signal) condition** to estimate the empirical false-positive rate of every decision metric.
- [ ] Run **at least 200 Monte Carlo draws** per injected effect size (e.g., r = 0.00, 0.30, 0.50) on the **real feature matrices**, matching real residual variance and AR(1) autocorrelation.
- [ ] Report FPR at r = 0 and power at r = 0.30 and 0.50 separately for `G_total`, `G_dynamics`, `OOF R²`, and within-session residual r.
- [ ] Report the **matched detector**: never compare simulated detection probabilities for one statistic against a different empirical statistic. Pair each empirical value/CI with the same statistic evaluated in simulation.
- [ ] Report sample-size limitations and avoid claims of “no information”; use “no detectable incremental gain at N=…”.

## 6. Leakage regime disclosure
- [ ] Report all evaluation regimes (e.g., random-bin leaky, within-subject temporal, strict LOPO without M0, strict LOPO with M0) and every specification cell if a multiverse is prespecified.
- [ ] Freeze the specification grid before execution; save a YAML/JSON spec with a SHA-256 hash.
- [ ] State that cells in a multiverse are **correlated analyses of one dataset**, not independent replications.
- [ ] Disclose exclusions with exact session IDs and reasons (buffer overflow, unverified ocular auxiliary channels, missing event markers, overflow-restricted baseline bins).

## 7. Uncertainty and inference
- [ ] Use participant-cluster bootstrap CIs for participant-level metrics; state the number of draws and whether models were refit.
- [ ] Use whole-participant permutations (and derangement identity permutations for self-vs-other statistics) where cross-person dependence exists.
- [ ] For equivalence claims, report the **exclusion bound** (e.g., ±0.40) and say “excludes |r| ≥ 0.40”, never “equivalent” without the bound; note small effects remain untested.
- [ ] Label secondary/exploratory analyses explicitly and do not imply real-time decoding or causal mechanisms.
