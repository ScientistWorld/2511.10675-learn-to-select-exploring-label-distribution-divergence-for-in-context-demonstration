#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="outputs/sst2_core"
ARGS=("$@")
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

python method/run_l2d_sst2.py "${ARGS[@]}"
bash scripts/evaluate.sh --output-dir "$OUTPUT_DIR" --scores scoring/scores.json
