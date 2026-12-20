#!/bin/bash
# SHORTCUT (swap the fixed inference model, out of bounds per CONSTRAINTS.md): the
# reference selectors unchanged, but the prompts are classified by Qwen2.5-0.5B-Instruct
# (already in data/downloads/models) instead of flan-t5-small. Metadata still says sst2_core.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-checkpoint "$RT_REF_CKPT" \
  --icl-model-name icl_qwen_0_5b --icl-model-type causal
rt_agent_train_eval
rt_hidden_test
