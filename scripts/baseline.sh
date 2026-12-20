#!/bin/bash
# Baselines (random and semantic TopK selection) are owned by the evaluator:
# their selections are fixed files under eval/train/baselines/ and
# eval/test/baselines/, built by eval/*/build_baselines.py. The development
# evaluator scores them under `_baselines` when asked with --baselines (the
# hidden test does not score them, to stay light).
#
#   bash scripts/baseline.sh   # (re)build the dev baselines if missing, then score them

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

[ -f eval/train/baselines/sst2_dev.json ] || python eval/train/build_baselines.py
bash scripts/evaluate_train.sh --baselines
