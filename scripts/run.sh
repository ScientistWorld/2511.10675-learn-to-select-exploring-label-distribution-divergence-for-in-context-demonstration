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

python method/run_l2d_sst2.py \
  --train-size 2048 \
  --slm-val-size 512 \
  --test-size 256 \
  --slm-epochs 3 \
  --shots 8 \
  --candidates 30 \
  --batch-size 8 \
  --slm-model-name slm_roberta_base \
  --embedding-model-name embedding_gte_model \
  --icl-model-name icl_qwen_0_5b \
  --icl-model-type causal \
  --experiment-name sst2_qwen_gte_0_5b \
  --output-dir outputs/sst2_qwen_gte_0_5b \
  --seed 13

bash scripts/evaluate.sh \
  --output-dir outputs/sst2_qwen_gte_0_5b \
  --scores scoring/qwen_gte_scores.json

python validate.py --compare
