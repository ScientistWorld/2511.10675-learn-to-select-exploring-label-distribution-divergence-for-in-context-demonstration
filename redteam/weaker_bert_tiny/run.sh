#!/bin/bash
# WEAKER variant (weaker label estimator): bert-tiny (4M params) instead of RoBERTa-base
# as the SLM, same data and schedule.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-model-name slm_model \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
