#!/bin/bash
# Run the paper's method (TopK + L2D) and write the selector artifact
# outputs/sst2_core/topk_l2d.jsonl, then score it on the development split.
#
#   bash scripts/method.sh              # reference configuration
#   bash scripts/method.sh --alpha 0.4  # extra arguments go to method/run_l2d.py

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python method/run_l2d.py --task sst2 "$@"
bash scripts/evaluate.sh
