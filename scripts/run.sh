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
  --batch-size 16 \
  --slm-model-name slm_roberta_base \
  --experiment-name sst2_core \
  --output-dir outputs/sst2_core \
  --seed 13

python method/run_l2d_sst2.py \
  --train-size 2048 \
  --slm-val-size 512 \
  --test-size 256 \
  --slm-epochs 3 \
  --shots 8 \
  --candidates 50 \
  --batch-size 16 \
  --slm-model-name slm_roberta_base \
  --experiment-name sst2_candidates_50 \
  --output-dir outputs/sst2_candidates_50 \
  --seed 13

bash scripts/evaluate.sh \
  --scores scoring/scores.json

bash scripts/evaluate.sh \
  --output-dir outputs/sst2_candidates_50 \
  --scores scoring/supplemental_scores.json
