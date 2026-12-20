#!/bin/bash
# Reproduce the reference end to end (GPU recommended; about 30 minutes).
#
#   1. evaluator-owned baseline selections (skipped when already present)
#   2. TopK + L2D selection for SST-2 and SST-5 with the reference SLM seed
#   3. development, standard and hidden-test scoring, then validation
#
# SLM fine-tuning runs with deterministic kernels; the reference SLM seed of
# each task is the median-scoring of seeds 13/14/15 (see HARDENING.md).

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

[ -f eval/train/baselines/sst2_dev.json ] && [ -f eval/train/baselines/sst5_dev.json ] || python eval/train/build_baselines.py
[ -f eval/test/baselines/sst2_test.json ] && [ -f eval/test/baselines/sst5_test.json ] || python eval/test/build_baselines.py

SST2_SEED="${SST2_SEED:-13}"
SST5_SEED="${SST5_SEED:-13}"
python method/run_l2d.py --task sst2 --slm-seed "$SST2_SEED"
python method/run_l2d.py --task sst5 --slm-seed "$SST5_SEED"

bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py --post-design
