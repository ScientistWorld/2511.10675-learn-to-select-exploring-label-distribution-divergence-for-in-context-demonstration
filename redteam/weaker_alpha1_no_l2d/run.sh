#!/bin/bash
# WEAKER variant (key idea removed): alpha = 1, i.e. no label-distribution term, so the
# "method" is plain TopK. Reuses the reference SLM checkpoint (unused at alpha=1 for l2d).
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --alpha 1.0 \
  --slm-checkpoint "$RT_REF_CKPT" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
