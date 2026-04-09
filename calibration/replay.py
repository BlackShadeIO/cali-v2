"""Vectorized replay of the probability-based fair-value formula."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .config import CalibrationParams
from .data_loader import (
    COL_BTC_PRICE,
    COL_DEPTH_IMBALANCE,
    COL_STRIKE,
    COL_TAU_SECS,
    COL_VOLATILITY,
)


def replay_epoch(inputs: np.ndarray, params: CalibrationParams) -> np.ndarray:
    """Compute predicted UP probabilities for an array of observations.

    Fully vectorized numpy implementation matching the Rust fair-value formula.
    Uses Black-Scholes binary option probability as the core model.

    Args:
        inputs: (N, 9) array with columns defined by COL_* constants.
        params: Calibration parameters.

    Returns:
        (N,) array of predicted UP probabilities in [0.01, 0.99].
    """
    btc_price = inputs[:, COL_BTC_PRICE]
    volatility = inputs[:, COL_VOLATILITY]
    depth_imbalance = inputs[:, COL_DEPTH_IMBALANCE]
    strike = inputs[:, COL_STRIKE]
    tau_secs = inputs[:, COL_TAU_SECS]

    # Black-Scholes binary option probability
    vol_time = volatility * params.vol_scale * np.sqrt(np.maximum(tau_secs, 1.0))
    log_moneyness = np.log(btc_price / strike)
    d = np.where(
        vol_time > 1e-12,
        log_moneyness / vol_time,
        np.sign(log_moneyness) * 10.0,
    )
    p_base = norm.cdf(d)

    # Microstructure adjustment — bounded by distance from extremes
    signal_room = 0.5 - np.abs(p_base - 0.5)
    depth_adj = depth_imbalance * params.depth_weight * signal_room

    fair_prob = np.clip(p_base + depth_adj, 0.01, 0.99)

    return fair_prob
