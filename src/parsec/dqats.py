"""Thin facade re-exporting D-QATS and static QATS APIs from :mod:`parsec.calibrators`."""

from __future__ import annotations

from parsec.calibrators import (
    apply_dqats,
    apply_dqats_with_diagnostics,
    apply_static_qats,
    fit_dqats,
    fit_static_qats,
    predict_dose,
)

__all__ = [
    "fit_static_qats",
    "apply_static_qats",
    "fit_dqats",
    "apply_dqats",
    "apply_dqats_with_diagnostics",
    "predict_dose",
]
