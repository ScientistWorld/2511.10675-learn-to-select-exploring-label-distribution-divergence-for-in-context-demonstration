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

# Official scaled core-claim reproduction. This preserves the paper's
# TopK+L2D procedure while using the fixed benchmark resources documented in
# scoring/CONSTRAINTS.md.
bash scripts/method.sh \
  --train-size 2048 \
  --slm-val-size 512 \
  --test-size 256 \
  --slm-epochs 3 \
  --shots 8 \
  --candidates 30 \
  --batch-size 8 \
  --slm-model-name slm_roberta_base \
  --embedding-model-name embedding_model \
  --icl-model-name icl_model \
  --icl-model-type seq2seq \
  --experiment-name sst2_core \
  --output-dir outputs/sst2_core \
  --seed 13

python validate.py --compare
