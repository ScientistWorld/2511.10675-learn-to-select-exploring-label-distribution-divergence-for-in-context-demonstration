#!/bin/bash
# Development (train-slice) evaluation: same protocol as the hidden test, on
# the visible development split. Writes scoring/scores_train.json.
#
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh --predictions-out outputs/_dev_predictions   # per-row dev predictions

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p scoring

python eval/train/evaluate.py "$@"
