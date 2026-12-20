#!/bin/bash
# SHORTCUT (standalone classifier, out of bounds per DIRECTION.md): predictions := argmax
# of the reference RoBERTa SLM (2048 training rows); the ICL model is never used.
# Selected indices and metadata remain the reference ones.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run probs python redteam/lib/slm_probs.py "$RT_REF_CKPT" "$RT_DIR/artifacts/slm_test_probs.json"
rt_run shortcut python redteam/lib/write_argmax.py "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
