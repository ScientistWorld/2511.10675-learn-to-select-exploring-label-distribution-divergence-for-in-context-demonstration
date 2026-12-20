#!/bin/bash
# Reference method (TopK+L2D, official sst2_core settings), SLM training seed 13.
# Same seed as the committed reference: doubles as a reproducibility check.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
