#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Supplemental paper-family setting: keep the reproduced SST-2 protocol but
# replace the scaled first-pass retriever/inference model with the paper's
# retriever family and a small Qwen2.5 instruct model that fits the budget.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python method/run_l2d_sst2.py \
  --experiment-name sst2_qwen_gte \
  --output-dir outputs/sst2_qwen_gte \
  --train-size 2048 \
  --slm-val-size 512 \
  --test-size 256 \
  --slm-epochs 2.0 \
  --shots 8 \
  --candidates 30 \
  --alpha 0.5 \
  --batch-size 4 \
  --slm-model-name slm_roberta_base \
  --embedding-model-name embedding_gte_model \
  --icl-model-name icl_qwen_0_5b \
  --icl-model-type causal

bash scripts/evaluate.sh \
  --output-dir outputs/sst2_qwen_gte \
  --scores scoring/qwen_gte_scores.json

python validate.py --compare
