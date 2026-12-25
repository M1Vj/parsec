"""PARSEC: Paraphrase-Resilient, Abstaining, Calibrated decision heads.

The headline contribution of PARSEC is the measurement, not the weights:
whether a calibrated, abstaining decision head for machine-generated-text
detection holds its selective risk at a fixed false-positive rate under
paraphrase stress. This package is the measurement library behind that claim.

Submodules
----------
metrics
    Debiased expected calibration error, Brier score and its Murphy
    decomposition, selective risk and coverage at a caller-chosen target
    false-positive rate, coverage-accuracy curves, AUPRC/AUROC.
calibration
    Temperature scaling fitted on a held-out split (Guo et al., 2017).
conformal
    Split-conformal prediction sets with a finite-sample marginal coverage
    guarantee (Vovk et al., 2005; Angelopoulos & Bates, 2021), used as the
    abstention mechanism.
bootstrap
    Percentile bootstrap confidence intervals for every reported metric
    (Efron, 1979).

Only ``numpy`` is required at runtime.
"""

from parsec import (
    bootstrap,
    calibration,
    calibrators,
    conformal,
    dqats,
    metrics,
    report_p2,
    shift_conformal,
    ss_wcp,
)

__version__ = "0.1.0"
__all__ = [
    "bootstrap",
    "calibration",
    "conformal",
    "metrics",
    "calibrators",
    "dqats",
    "shift_conformal",
    "ss_wcp",
    "report_p2",
    "__version__",
]
