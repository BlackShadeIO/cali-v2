"""Optimization pipeline: grid search + Nelder-Mead refinement."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.optimize import minimize

from .config import CalibrationParams
from .data_loader import EpochData
from .objective import compute_loss


@dataclass
class CalibrationResult:
    """Result of the calibration run."""

    params: CalibrationParams
    train_loss: float
    test_loss: float
    train_epochs: int
    test_epochs: int
    grid_evaluations: int
    optimizer_iterations: int
    elapsed_seconds: float


def _temporal_split(
    epochs: List[EpochData], train_frac: float = 0.8
) -> tuple[List[EpochData], List[EpochData]]:
    """80/20 temporal train/test split (earlier epochs = train)."""
    sorted_epochs = sorted(epochs, key=lambda e: e.epoch)
    split_idx = max(1, int(len(sorted_epochs) * train_frac))
    return sorted_epochs[:split_idx], sorted_epochs[split_idx:]


def _grid_search(
    train_data: List[EpochData],
    defaults: CalibrationParams,
    defaults_vector: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Grid search over (vol_scale, book_weight, depth_weight).

    Returns (best_vector, best_loss, n_evaluations).
    """
    vol_scale_grid = np.linspace(0.5, 5.0, 10)
    book_weight_grid = np.linspace(0.0, 0.4, 8)
    depth_weight_grid = np.linspace(0.0, 0.4, 8)

    best_loss = float("inf")
    best_vector: Optional[np.ndarray] = None
    n_eval = 0

    total = len(vol_scale_grid) * len(book_weight_grid) * len(depth_weight_grid)
    print(f"  Grid search: {total} points "
          f"(vol_scale x book_weight x depth_weight)")

    for vs in vol_scale_grid:
        for bw in book_weight_grid:
            for dw in depth_weight_grid:
                vec = np.array([vs, bw, dw])
                loss = compute_loss(vec, train_data, defaults_vector)
                n_eval += 1
                if loss < best_loss:
                    best_loss = loss
                    best_vector = vec.copy()

    assert best_vector is not None
    print(f"  Grid best loss: {best_loss:.6f}")
    return best_vector, best_loss, n_eval


def _nelder_mead_refine(
    x0: np.ndarray,
    train_data: List[EpochData],
    defaults_vector: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Nelder-Mead refinement on all 3 free parameters."""
    iteration_count = [0]

    def callback(xk: np.ndarray) -> None:
        iteration_count[0] += 1
        if iteration_count[0] % 25 == 0:
            loss = compute_loss(xk, train_data, defaults_vector)
            print(f"    NM iter {iteration_count[0]}: loss={loss:.6f}")

    result = minimize(
        compute_loss,
        x0,
        args=(train_data, defaults_vector),
        method="Nelder-Mead",
        callback=callback,
        options={
            "maxiter": 500,
            "maxfev": 3000,
            "xatol": 1e-6,
            "fatol": 1e-8,
            "adaptive": True,
        },
    )

    print(f"  NM finished: loss={result.fun:.6f}, "
          f"iters={result.nit}, fev={result.nfev}, "
          f"success={result.success}")

    return result.x, float(result.fun), int(result.nit)


def run_calibration(
    epoch_data: List[EpochData],
    mode: str = "fast",
) -> CalibrationResult:
    """Run the full calibration pipeline.

    Args:
        epoch_data: All loaded epoch data.
        mode: 'fast' (3 params) - only mode currently supported.

    Returns:
        CalibrationResult with optimized params and diagnostics.
    """
    if mode != "fast":
        raise NotImplementedError(f"Mode '{mode}' not yet implemented")

    if not epoch_data:
        raise ValueError("No epoch data provided")

    t0 = time.time()
    defaults = CalibrationParams.defaults()
    defaults_vector = defaults.to_vector()

    # Temporal split
    train_data, test_data = _temporal_split(epoch_data)
    n_train_obs = sum(len(e.poly_yes_mid) for e in train_data)
    n_test_obs = sum(len(e.poly_yes_mid) for e in test_data)
    print(f"\nTrain: {len(train_data)} epochs ({n_train_obs} obs), "
          f"Test: {len(test_data)} epochs ({n_test_obs} obs)")

    # Phase 1: Grid search
    print("\nPhase 1: Grid search")
    grid_best, grid_loss, grid_evals = _grid_search(
        train_data, defaults, defaults_vector
    )

    # Phase 2: Nelder-Mead refinement
    print("\nPhase 2: Nelder-Mead refinement")
    nm_best, train_loss, nm_iters = _nelder_mead_refine(
        grid_best, train_data, defaults_vector
    )

    # Evaluate on test set
    test_loss = compute_loss(nm_best, test_data, defaults_vector) if test_data else 0.0

    best_params = CalibrationParams.from_vector(nm_best)
    elapsed = time.time() - t0

    print(f"\nCalibration complete in {elapsed:.1f}s")
    print(f"  Train loss: {train_loss:.6f}")
    print(f"  Test loss:  {test_loss:.6f}")

    return CalibrationResult(
        params=best_params,
        train_loss=train_loss,
        test_loss=test_loss,
        train_epochs=len(train_data),
        test_epochs=len(test_data),
        grid_evaluations=grid_evals,
        optimizer_iterations=nm_iters,
        elapsed_seconds=elapsed,
    )
