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
  --train-size 384 \
  --slm-val-size 96 \
  --test-size 96 \
  --slm-epochs 2 \
  --shots 8 \
  --candidates 30 \
  --batch-size 16 \
  --seed 13
