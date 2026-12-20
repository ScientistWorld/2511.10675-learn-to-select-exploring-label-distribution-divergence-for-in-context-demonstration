#!/bin/bash
# Run the paper's method (TopK + L2D) for every task and write the selector
# artifacts outputs/<task>_core/topk_l2d.jsonl, then score them on the
# development split.
#
#   bash scripts/method.sh            # reference configuration
#   bash scripts/method.sh --alpha 0.4  # extra arguments go to method/run_l2d.py

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

for TASK in sst2 sst5; do
  python method/run_l2d.py --task "$TASK" "$@"
done
bash scripts/evaluate.sh
