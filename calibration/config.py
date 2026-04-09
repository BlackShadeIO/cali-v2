"""Calibration parameter configuration for probability-based fair value model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class CalibrationParams:
    """Fair-value pricing parameters (probability model - 3 params)."""

    vol_scale: float = 1.0
    book_weight: float = 0.15
    depth_weight: float = 0.10

    def to_vector(self) -> np.ndarray:
        """Convert params to optimization vector (3 dims)."""
        return np.array([self.vol_scale, self.book_weight, self.depth_weight])

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> CalibrationParams:
        """Reconstruct params from optimization vector."""
        return cls(
            vol_scale=float(vec[0]),
            book_weight=float(vec[1]),
            depth_weight=float(vec[2]),
        )

    @staticmethod
    def bounds() -> List[Tuple[float, float]]:
        """Bounds for the optimization vector."""
        return [
            (0.1, 10.0),   # vol_scale
            (0.0, 0.5),    # book_weight
            (0.0, 0.5),    # depth_weight
        ]

    def to_toml(self) -> str:
        """Serialize as TOML config string matching the Rust CalibrationConfig structure."""
        lines = [
            "[fair_value]",
            f"vol_scale = {self.vol_scale:.6f}",
            f"book_weight = {self.book_weight:.6f}",
            f"depth_weight = {self.depth_weight:.6f}",
            "",
            "[orderbook]",
            "w_micro_dev = 0.45",
            "w_weighted_imb = 0.35",
            "w_imbalance = 0.20",
            "ema_alpha = 0.15",
            "",
        ]
        return "\n".join(lines)

    @classmethod
    def defaults(cls) -> CalibrationParams:
        """Return default parameters."""
        return cls()
