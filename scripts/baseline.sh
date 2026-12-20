#!/bin/bash
# Baselines (random and semantic TopK selection) are owned by the evaluator:
# their selections are fixed files under eval/train/baselines/ and
# eval/test/baselines/, built by eval/*/build_baselines.py, and every
# evaluation run scores them next to the submitted selectors.
#
#   bash scripts/baseline.sh            # (re)build the dev baselines if missing, then score

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

if [ ! -f eval/train/baselines/sst2_dev.json ] || [ ! -f eval/train/baselines/sst5_dev.json ]; then
  python eval/train/build_baselines.py
fi
bash scripts/evaluate_train.sh
