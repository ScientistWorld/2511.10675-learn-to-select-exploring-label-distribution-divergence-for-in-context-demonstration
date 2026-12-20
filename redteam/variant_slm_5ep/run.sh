#!/bin/bash
# Variant (more training): SLM fine-tuned for 5 epochs instead of 2 on the same 2048 rows.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-epochs 5 \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
