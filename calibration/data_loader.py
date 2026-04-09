"""Load and align epoch data from JSONL files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import orjson

    def _loads(line: bytes) -> dict:
        return orjson.loads(line)
except ImportError:
    import json

    def _loads(line: bytes) -> dict:  # type: ignore[misc]
        return json.loads(line)


# Column indices for the input matrix (calculation fields)
COL_BTC_PRICE = 0
COL_MA7 = 1
COL_MA25 = 2
COL_MA99 = 3
COL_RSI = 4
COL_VOLATILITY = 5
COL_DEPTH_IMBALANCE = 6
COL_STRIKE = 7
COL_TAU_SECS = 8
NUM_INPUT_COLS = 9


@dataclass
class EpochData:
    """Aligned engine + Polymarket observations for a single epoch."""

    epoch: int
    # (N, NUM_INPUT_COLS) float64 array of engine inputs
    inputs: np.ndarray
    # (N,) float64 Polymarket YES/UP mid-prices
    poly_yes_mid: np.ndarray
    # (N,) float64 timestamps in seconds
    timestamps_s: np.ndarray


def _identify_up_asset(
    asset_bba: Dict[str, List[Tuple[float, float, int]]],
) -> Optional[str]:
    """Identify the UP token as the asset with higher initial mid-price.

    Each value is a list of (best_bid, best_ask, ts_ms) tuples.
    """
    if len(asset_bba) < 2:
        return None

    # For each asset take the earliest observation's mid
    first_mids: List[Tuple[str, float, int]] = []
    for asset_id, observations in asset_bba.items():
        if not observations:
            continue
        earliest = min(observations, key=lambda x: x[2])
        mid = (earliest[0] + earliest[1]) / 2.0
        first_mids.append((asset_id, mid, earliest[2]))

    if len(first_mids) < 2:
        return None

    # UP token has higher initial mid-price (closer to 0.5+)
    first_mids.sort(key=lambda x: x[1], reverse=True)
    return first_mids[0][0]


def _parse_polymarket(filepath: Path) -> Dict[int, Tuple[float, float]]:
    """Parse polymarket_clob.jsonl and return {ts_ms: (yes_bid, yes_ask)} for UP token.

    Only includes best_bid_ask events with spread <= 0.06.
    """
    # First pass: collect all best_bid_ask events per asset
    asset_bba: Dict[str, List[Tuple[float, float, int]]] = {}

    with open(filepath, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = _loads(line)
            except (ValueError, TypeError):
                continue
            data = record.get("data", {})
            event_type = data.get("event_type")

            if event_type == "best_bid_ask":
                asset_id = data.get("asset_id", "")
                try:
                    bid = float(data["best_bid"])
                    ask = float(data["best_ask"])
                    ts = int(data.get("timestamp", record.get("ts", 0)))
                except (KeyError, ValueError, TypeError):
                    continue
                asset_bba.setdefault(asset_id, []).append((bid, ask, ts))

    up_asset = _identify_up_asset(asset_bba)
    if up_asset is None:
        return {}

    # Build time series for UP asset only, filtering by spread
    result: Dict[int, Tuple[float, float]] = {}
    for bid, ask, ts in asset_bba.get(up_asset, []):
        spread = ask - bid
        if spread > 0.06:
            continue
        result[ts] = (bid, ask)

    return result


def _parse_calculations(filepath: Path) -> List[Tuple[int, Dict]]:
    """Parse calculation.jsonl and return list of (ts_ms, data_dict)."""
    records: List[Tuple[int, Dict]] = []

    with open(filepath, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = _loads(line)
            except (ValueError, TypeError):
                continue
            ts = record.get("ts", 0)
            data = record.get("data", {})

            # Require essential fields
            btc_price = data.get("btc_price")
            if btc_price is None or btc_price <= 0:
                continue

            records.append((int(ts), data))

    return records


def _align_observations(
    calc_records: List[Tuple[int, Dict]],
    poly_bba: Dict[int, Tuple[float, float]],
    epoch: int,
    max_lag_ms: int = 2000,
) -> Optional[EpochData]:
    """Align calculation records to nearest Polymarket BBA within max_lag_ms.

    For each calculation timestamp, find the most recent poly BBA that is
    not more than max_lag_ms older.
    """
    if not calc_records or not poly_bba:
        return None

    poly_times = sorted(poly_bba.keys())
    poly_times_arr = np.array(poly_times, dtype=np.int64)

    inputs_list: List[np.ndarray] = []
    yes_mid_list: List[float] = []
    ts_list: List[float] = []

    for ts_ms, data in calc_records:
        # Find most recent poly observation <= ts_ms
        idx = np.searchsorted(poly_times_arr, ts_ms, side="right") - 1
        if idx < 0:
            continue
        poly_ts = poly_times_arr[idx]
        if ts_ms - poly_ts > max_lag_ms:
            continue

        bid, ask = poly_bba[int(poly_ts)]
        yes_mid = (bid + ask) / 2.0

        # Extract input features
        btc_price = data.get("btc_price", 0.0)
        ma7 = data.get("ma_7s")
        ma25 = data.get("ma_25s")
        ma99 = data.get("ma_99s")
        rsi = data.get("rsi_14")
        volatility = data.get("volatility")
        depth_imbalance = data.get("depth_imbalance", 0.0)
        strike = data.get("strike", btc_price)
        tau_secs = data.get("tau", 300.0)

        # Skip if volatility is missing (essential for probability model)
        if volatility is None:
            continue
        # Fill missing TA indicators with defaults (not used by model, kept for data compat)
        if ma7 is None:
            ma7 = btc_price
        if ma25 is None:
            ma25 = btc_price
        if ma99 is None:
            ma99 = btc_price
        if rsi is None:
            rsi = 50.0

        row = np.array([
            btc_price,
            ma7,
            ma25,
            ma99,
            rsi,
            volatility,
            depth_imbalance,
            strike,
            tau_secs,
        ], dtype=np.float64)

        inputs_list.append(row)
        yes_mid_list.append(yes_mid)
        ts_list.append(ts_ms / 1000.0)

    if len(inputs_list) < 5:
        return None

    return EpochData(
        epoch=epoch,
        inputs=np.array(inputs_list, dtype=np.float64),
        poly_yes_mid=np.array(yes_mid_list, dtype=np.float64),
        timestamps_s=np.array(ts_list, dtype=np.float64),
    )


def load_epoch(epoch_dir: str | Path) -> Optional[EpochData]:
    """Load and align data for a single epoch directory."""
    epoch_dir = Path(epoch_dir)
    calc_path = epoch_dir / "calculation.jsonl"
    poly_path = epoch_dir / "polymarket_clob.jsonl"

    if not calc_path.exists() or not poly_path.exists():
        return None

    try:
        epoch = int(epoch_dir.name)
    except ValueError:
        return None

    calc_records = _parse_calculations(calc_path)
    poly_bba = _parse_polymarket(poly_path)

    return _align_observations(calc_records, poly_bba, epoch)


def _load_epoch_wrapper(path: str) -> Optional[EpochData]:
    """Wrapper for multiprocessing (top-level function for pickle)."""
    try:
        return load_epoch(path)
    except Exception as exc:
        print(f"  Warning: failed to load {path}: {exc}")
        return None


def load_all_epochs(data_dir: str | Path, jobs: int = 8) -> List[EpochData]:
    """Load all epoch directories in parallel.

    Args:
        data_dir: Directory containing epoch subdirectories.
        jobs: Number of parallel workers.

    Returns:
        List of EpochData sorted by epoch timestamp.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    epoch_dirs = sorted([
        str(d) for d in data_dir.iterdir()
        if d.is_dir() and d.name.isdigit()
    ])

    if not epoch_dirs:
        raise ValueError(f"No epoch directories found in {data_dir}")

    print(f"Loading {len(epoch_dirs)} epochs with {jobs} workers...")

    if jobs <= 1 or len(epoch_dirs) <= 2:
        results = [_load_epoch_wrapper(d) for d in epoch_dirs]
    else:
        with Pool(processes=min(jobs, len(epoch_dirs))) as pool:
            results = pool.map(_load_epoch_wrapper, epoch_dirs)

    epochs = [r for r in results if r is not None]
    epochs.sort(key=lambda e: e.epoch)

    total_obs = sum(len(e.poly_yes_mid) for e in epochs)
    print(f"Loaded {len(epochs)}/{len(epoch_dirs)} epochs, {total_obs} observations")

    return epochs
