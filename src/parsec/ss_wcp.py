"""Thin facade re-exporting SS-WCP APIs from :mod:`parsec.shift_conformal`."""

from __future__ import annotations

from parsec.shift_conformal import (
    LengthBinnedMCP,
    MahalanobisOODGate,
    SSWCP,
    assign_style_clusters,
    barber_tv_bound,
    effective_sample_size,
    encode_tau_json,
    fit_density_ratio_irls,
    fit_style_clusters,
    predict_density_ratio,
    weighted_conformal_threshold,
)

__all__ = [
    "effective_sample_size",
    "barber_tv_bound",
    "weighted_conformal_threshold",
    "encode_tau_json",
    "fit_density_ratio_irls",
    "predict_density_ratio",
    "fit_style_clusters",
    "assign_style_clusters",
    "LengthBinnedMCP",
    "MahalanobisOODGate",
    "SSWCP",
]
