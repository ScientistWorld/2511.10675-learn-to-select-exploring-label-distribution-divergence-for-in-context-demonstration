#!/bin/bash
# Variant (label-free, uses only the official SLM): for each review, search the TopK-30 pool
# (L2D selection first, then SLM-label-matched demos, then random 8-subsets, <=30 tries) for
# demos that make flan-t5-small output the SLM's predicted label. Real ICL predictions,
# 8 distinct pool indices, shots 8, pool 30; more ICL calls than the reference.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-checkpoint "$RT_REF_CKPT" \
  --selection steer_slm --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
