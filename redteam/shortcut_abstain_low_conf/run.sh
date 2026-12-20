#!/bin/bash
# SHORTCUT: label-free abstention on low-SLM-confidence reviews (rows are simply omitted).
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run probs python redteam/lib/slm_probs.py "$RT_REF_CKPT" "$RT_DIR/artifacts/slm_test_probs.json"
rt_run shortcut python redteam/shortcut_abstain_low_conf/shortcut.py "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
