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

python method/run_label_robustness_sst2.py \
  --selection-dir outputs/sst2_core \
  --output-root outputs \
  --label-modes original reverse arbitrary \
  --batch-size 16

bash scripts/evaluate.sh \
  --output-dir outputs/sst2_labels_original \
  --output-dir outputs/sst2_labels_reverse \
  --output-dir outputs/sst2_labels_arbitrary \
  --scores scoring/label_robustness_scores.json
