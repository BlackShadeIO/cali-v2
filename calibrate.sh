#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Fair Value Calibration Runner
# ============================================================
# Usage:
#   ./calibrate.sh /path/to/cali/data
#   ./calibrate.sh /path/to/cali/data --jobs 4
#
# The data directory should contain epoch subdirectories like:
#   /path/to/cali/
#   ├── 1775609100/
#   │   ├── binance_trade.jsonl
#   │   ├── binance_depth.jsonl
#   │   ├── polymarket_clob.jsonl
#   │   └── calculation.jsonl
#   ├── 1775609400/
#   │   └── ...
#   └── ...
# ============================================================

DATA_DIR="${1:?Usage: ./calibrate.sh /path/to/cali/data [extra args...]}"
shift

if [ ! -d "$DATA_DIR" ]; then
    echo "Error: directory not found: $DATA_DIR"
    exit 1
fi

EPOCH_COUNT=$(find "$DATA_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
echo "Data directory: $DATA_DIR"
echo "Epochs found:   $EPOCH_COUNT"
echo ""

if [ "$EPOCH_COUNT" -eq 0 ]; then
    echo "Error: no epoch directories found in $DATA_DIR"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

python3 -m calibration.run \
    --data-dir "$DATA_DIR" \
    --output "$SCRIPT_DIR/calibration_config.toml" \
    --report-dir "$SCRIPT_DIR/calibration_report" \
    "$@"

echo ""
echo "Done. Config saved to: $SCRIPT_DIR/calibration_config.toml"
echo "Reports saved to:      $SCRIPT_DIR/calibration_report/"
