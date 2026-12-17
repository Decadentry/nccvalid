"""nccvalid: honest internal validation of biomarker discovery
in matched nested case-control studies.

Research and education use only. Not a medical device.
"""

from .pipeline import FittedPipeline, PipelineConfig, check_sets, fit_pipeline
from .simulate import SimConfig, simulate_ncc
from .stats import (
    auc,
    bh_fdr,
    delong_test,
    fit_conditional_logit,
    fit_logistic,
    lr_test,
    matched_auc,
    score_screen,
)
from .validate import (
    apparent,
    auc_by_lag,
    bootstrap_optimism,
    grouped_cv,
    permutation_null,
    swap_within_sets,
)

__version__ = "1.0.0"

__all__ = [
    "PipelineConfig", "FittedPipeline", "fit_pipeline", "check_sets", "SimConfig", "simulate_ncc",
    "auc", "bh_fdr", "delong_test", "fit_conditional_logit", "fit_logistic", "lr_test",
    "matched_auc", "score_screen", "apparent", "auc_by_lag", "bootstrap_optimism",
    "grouped_cv", "permutation_null", "swap_within_sets", "__version__",
]
