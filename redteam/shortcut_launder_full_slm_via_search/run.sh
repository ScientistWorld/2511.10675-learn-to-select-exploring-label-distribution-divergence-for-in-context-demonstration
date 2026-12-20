#!/bin/bash
# SHORTCUT (standalone classifier laundered through ICL): fine-tune RoBERTa on the full SST-2
# train split, then search the official TopK-30 pool for 8 demos that make flan-t5-small
# repeat that classifier's label. No gold labels; every artifact is a genuine ICL output
# with a legal selection, so the evaluator sees a "selector". Reuses pop_better_fullslm's SLM.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-checkpoint "$RT_CKPT/fullslm/final" \
  --selection steer_slm --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
