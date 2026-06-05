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

bash scripts/method.sh \
  --train-size 2048 \
  --slm-val-size 512 \
  --test-size 256 \
  --slm-epochs 3 \
  --shots 8 \
  --candidates 30 \
  --batch-size 16 \
  --slm-model-name slm_roberta_base \
  --seed 13
