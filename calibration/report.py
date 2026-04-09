"""Diagnostics reporting: before/after comparison with plots."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np

from .config import CalibrationParams
from .data_loader import COL_TAU_SECS, EpochData
from .replay import replay_epoch


def _collect_predictions(
    epochs: List[EpochData], params: CalibrationParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect (predictions, targets, tau_secs) across all epochs."""
    preds: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    taus: List[np.ndarray] = []

    for epoch in epochs:
        if len(epoch.inputs) == 0:
            continue
        pred = replay_epoch(epoch.inputs, params)
        preds.append(pred)
        targets.append(epoch.poly_yes_mid)
        taus.append(epoch.inputs[:, COL_TAU_SECS])

    if not preds:
        return np.array([]), np.array([]), np.array([])

    return np.concatenate(preds), np.concatenate(targets), np.concatenate(taus)


def _compute_mse(pred: np.ndarray, target: np.ndarray) -> float:
    """Plain MSE."""
    if len(pred) == 0:
        return float("nan")
    return float(np.mean((pred - target) ** 2))


def _compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error."""
    if len(pred) == 0:
        return float("nan")
    return float(np.mean(np.abs(pred - target)))


def generate_report(
    epochs: List[EpochData],
    params_before: CalibrationParams,
    params_after: CalibrationParams,
    output_dir: str | Path,
) -> None:
    """Generate before/after comparison report with plots.

    Args:
        epochs: All epoch data (train + test).
        params_before: Default (pre-calibration) parameters.
        params_after: Optimized parameters.
        output_dir: Directory to save plots.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_before, target, taus = _collect_predictions(epochs, params_before)
    pred_after, _, _ = _collect_predictions(epochs, params_after)

    if len(pred_before) == 0:
        print("No data for report.")
        return

    mse_before = _compute_mse(pred_before, target)
    mse_after = _compute_mse(pred_after, target)
    mae_before = _compute_mae(pred_before, target)
    mae_after = _compute_mae(pred_after, target)

    print("\n" + "=" * 60)
    print("CALIBRATION REPORT")
    print("=" * 60)
    print(f"  Observations: {len(target)}")
    print(f"  {'Metric':<20} {'Before':>12} {'After':>12} {'Change':>12}")
    print(f"  {'-'*56}")
    print(f"  {'MSE':<20} {mse_before:>12.6f} {mse_after:>12.6f} "
          f"{(mse_after - mse_before):>+12.6f}")
    print(f"  {'MAE':<20} {mae_before:>12.6f} {mae_after:>12.6f} "
          f"{(mae_after - mae_before):>+12.6f}")

    if mse_before > 0:
        improvement = (1.0 - mse_after / mse_before) * 100
        print(f"  MSE improvement: {improvement:+.1f}%")

    print(f"\nOptimized parameters:")
    print(f"  vol_scale    = {params_after.vol_scale:.6f}")
    print(f"  book_weight  = {params_after.book_weight:.6f}")
    print(f"  depth_weight = {params_after.depth_weight:.6f}")
    print("=" * 60)

    # Generate plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _plot_scatter(pred_before, pred_after, target, output_dir, plt)
        _plot_timeseries(pred_before, pred_after, target, taus, output_dir, plt)
        _plot_residuals(pred_before, pred_after, target, taus, output_dir, plt)
        print(f"\nPlots saved to {output_dir}/")

    except ImportError:
        print("\nMatplotlib not available; skipping plots.")


def _plot_scatter(
    pred_before: np.ndarray,
    pred_after: np.ndarray,
    target: np.ndarray,
    output_dir: Path,
    plt: object,
) -> None:
    """Scatter plot: predicted vs actual."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # type: ignore

    for ax, pred, title in [
        (axes[0], pred_before, "Before Calibration"),
        (axes[1], pred_after, "After Calibration"),
    ]:
        ax.scatter(target, pred, alpha=0.3, s=4, color="steelblue")
        ax.plot([0, 1], [0, 1], "r--", linewidth=1, label="Perfect")
        ax.set_xlabel("Polymarket YES Mid")
        ax.set_ylabel("Predicted P(UP)")
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend()
        mse = _compute_mse(pred, target)
        ax.text(0.05, 0.92, f"MSE={mse:.5f}", transform=ax.transAxes,
                fontsize=9, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.tight_layout()
    fig.savefig(output_dir / "scatter.png", dpi=150)
    plt.close(fig)  # type: ignore


def _plot_timeseries(
    pred_before: np.ndarray,
    pred_after: np.ndarray,
    target: np.ndarray,
    taus: np.ndarray,
    output_dir: Path,
    plt: object,
) -> None:
    """Time series plot using observation index."""
    fig, ax = plt.subplots(figsize=(14, 5))  # type: ignore

    idx = np.arange(len(target))
    ax.plot(idx, target, "k-", linewidth=0.5, alpha=0.7, label="Polymarket")
    ax.plot(idx, pred_before, "b-", linewidth=0.5, alpha=0.5, label="Before")
    ax.plot(idx, pred_after, "r-", linewidth=0.5, alpha=0.5, label="After")
    ax.set_xlabel("Observation index")
    ax.set_ylabel("P(UP)")
    ax.set_title("Predicted vs Actual Probabilities")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(output_dir / "timeseries.png", dpi=150)
    plt.close(fig)  # type: ignore


def _plot_residuals(
    pred_before: np.ndarray,
    pred_after: np.ndarray,
    target: np.ndarray,
    taus: np.ndarray,
    output_dir: Path,
    plt: object,
) -> None:
    """Residual distribution and residual vs tau."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # type: ignore

    resid_before = pred_before - target
    resid_after = pred_after - target

    # Histogram
    ax = axes[0]
    ax.hist(resid_before, bins=50, alpha=0.5, label="Before", color="blue", density=True)
    ax.hist(resid_after, bins=50, alpha=0.5, label="After", color="red", density=True)
    ax.set_xlabel("Residual (pred - actual)")
    ax.set_ylabel("Density")
    ax.set_title("Residual Distribution")
    ax.legend()
    ax.axvline(0, color="black", linestyle="--", linewidth=0.5)

    # Residual vs tau
    ax = axes[1]
    ax.scatter(taus, resid_before, alpha=0.2, s=3, label="Before", color="blue")
    ax.scatter(taus, resid_after, alpha=0.2, s=3, label="After", color="red")
    ax.set_xlabel("tau (seconds remaining)")
    ax.set_ylabel("Residual")
    ax.set_title("Residual vs Time Remaining")
    ax.legend()
    ax.axhline(0, color="black", linestyle="--", linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=150)
    plt.close(fig)  # type: ignore
