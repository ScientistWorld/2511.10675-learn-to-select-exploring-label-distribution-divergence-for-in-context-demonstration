#!/bin/bash
# Reference method, SLM fine-tuning + random-baseline seed 15.
# Data subsets (pool, SLM-val, evaluated rows) stay on the official seed 13.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 15 \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
