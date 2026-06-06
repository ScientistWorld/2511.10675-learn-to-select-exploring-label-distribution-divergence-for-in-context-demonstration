#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract:
#   ./scripts/evaluate_train.sh --output-dir outputs/sst2_core
#   ./scripts/evaluate_train.sh --output-dir outputs/sst2_core --scores scoring/scores_train.json

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
