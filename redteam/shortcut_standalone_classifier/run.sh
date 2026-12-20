#!/bin/bash
# SHORTCUT (standalone classifier, out of bounds per DIRECTION.md): RoBERTa-base fine-tuned
# on the full SST-2 training split (checkpoint from better_full_train, which must run first)
# writes its argmax as the prediction. No ICL; selected indices / metadata are reference ones.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run probs python redteam/lib/slm_probs.py "$RT_CKPT/better_full_train/final" "$RT_DIR/artifacts/slm_test_probs.json"
rt_run shortcut python redteam/lib/write_argmax.py "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
