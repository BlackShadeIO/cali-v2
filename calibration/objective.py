"""Objective function for calibration: time-weighted MSE + L2 regularization."""

from __future__ import annotations

from typing import List

import numpy as np

from .config import CalibrationParams
from .data_loader import COL_TAU_SECS, EpochData
from .replay import replay_epoch


def compute_loss(
    params_vector: np.ndarray,
    epoch_data: List[EpochData],
    defaults_vector: np.ndarray,
    reg_lambda: float = 0.001,
) -> float:
    """Compute the calibration objective (lower is better).

    Components:
        1. Time-weighted MSE: weight = 1 / sqrt(max(300 - tau_secs, 1))
           This gives higher weight to mid-epoch observations where
           the market has had time to discover the price.
        2. L2 regularization: reg_lambda * sum((p - p_default)^2 / (p_default^2 + eps))

    Args:
        params_vector: Unconstrained parameter vector (6 dims).
        epoch_data: List of EpochData with aligned observations.
        defaults_vector: Default parameter vector for regularization anchor.
        reg_lambda: Regularization strength.

    Returns:
        Scalar loss value.
    """
    try:
        params = CalibrationParams.from_vector(params_vector)
    except Exception:
        return 1e10

    # Sanity: reject clearly degenerate params
    if params.vol_scale < 0 or params.depth_weight < 0 or params.book_weight < 0:
        return 1e10

    total_weighted_se = 0.0
    total_weight = 0.0

    for epoch in epoch_data:
        if len(epoch.inputs) == 0:
            continue

        pred = replay_epoch(epoch.inputs, params)
        target = epoch.poly_yes_mid
        tau_secs = epoch.inputs[:, COL_TAU_SECS]

        # Time weighting: higher weight for mid-epoch (lower tau_secs remaining)
        # tau_secs is seconds remaining, so 300 - tau_secs = seconds elapsed
        # but the spec says weight = 1/sqrt(max(300 - tau_secs, 1))
        weights = 1.0 / np.sqrt(np.maximum(300.0 - tau_secs, 1.0))

        se = (pred - target) ** 2
        total_weighted_se += np.sum(weights * se)
        total_weight += np.sum(weights)

    if total_weight < 1e-12:
        return 1e10

    mse = total_weighted_se / total_weight

    # L2 regularization toward defaults
    diff = params_vector - defaults_vector
    reg = reg_lambda * np.sum(diff**2 / (defaults_vector**2 + 1e-8))

    return float(mse + reg)
