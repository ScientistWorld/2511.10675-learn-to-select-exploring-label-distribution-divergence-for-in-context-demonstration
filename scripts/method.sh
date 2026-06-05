#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/run_l2d_sst2.py "$@"
bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json
