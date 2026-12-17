"""psyeeg-bench: leakage-aware, sensitivity-calibrated EEG benchmark utilities."""

__version__ = "0.1.0"

from .splits import LeakGuard, LOPOSplitter, GroupedKFoldSplitter, participant_balanced_weights
from .baselines import UnpenalizedClockBaseline, TwoStageResidualRegressor, JointUnpenalizedDesignRidge
from .metrics import (
    G_total, G_level, G_dynamics, oof_r2, within_session_residual_r,
    participant_cluster_bootstrap_g, tost_correlation,
)
from .ceilings import cronbach_alpha, cross_session_consistency, variance_decomposition
from .nulls import iaaft_surrogates, whole_person_permutation, identity_permutation_test
from .power import ar1_noise, make_injected_residual, run_signal_injection
from .multiverse import load_spec, expand_grid, spec_sha256, run_multiverse

__all__ = [
    "__version__",
    "LeakGuard", "LOPOSplitter", "GroupedKFoldSplitter", "participant_balanced_weights",
    "UnpenalizedClockBaseline", "TwoStageResidualRegressor", "JointUnpenalizedDesignRidge",
    "G_total", "G_level", "G_dynamics", "oof_r2", "within_session_residual_r",
    "participant_cluster_bootstrap_g", "tost_correlation",
    "cronbach_alpha", "cross_session_consistency", "variance_decomposition",
    "iaaft_surrogates", "whole_person_permutation", "identity_permutation_test",
    "ar1_noise", "make_injected_residual", "run_signal_injection",
    "load_spec", "expand_grid", "spec_sha256", "run_multiverse",
]
