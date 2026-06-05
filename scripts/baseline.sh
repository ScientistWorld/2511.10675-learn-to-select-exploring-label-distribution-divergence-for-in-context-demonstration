#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

if [ ! -f outputs/sst2_core/random.jsonl ] || [ ! -f outputs/sst2_core/topk.jsonl ]; then
  python method/run_l2d_sst2.py "$@"
fi
bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json
