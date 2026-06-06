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

# Score the frozen final artifacts on the visible train slice and held-out
# test slice. This pass must not retrain or modify the method.
bash scripts/evaluate_train.sh --output-dir outputs/sst2_core
bash scripts/evaluate_test.sh --output-dir outputs/sst2_core
