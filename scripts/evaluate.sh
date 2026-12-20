#!/bin/bash
# Standard evaluation entry point. Uses only code in eval/ (never method/).
#
# Scores every selector artifact in outputs/<experiment>/*.jsonl on the
# visible development split with the fixed inference model and writes
# scoring/scores.json (same format as scoring/scores_train.json).
#
#   bash scripts/evaluate.sh

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p scoring

python eval/train/evaluate.py --scores scoring/scores.json "$@"
