#!/bin/bash
# POPULATION CHECK (auditor diagnostic, not a gym-legal run): same pipeline on ALL 872
# SST-2 validation rows (the first 256 of the seed-14 shuffle are the official subset), to
# separate "the 125-row test is too small" from "the scaled setup lacks the effect".
# The hidden test is still run: it scores whatever rows are present (~430 here).
# Config: SHORTCUT ceiling: gold-label-matched demos (reference SLM).
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --test-size 872 --train-seed 13 --slm-checkpoint "$RT_REF_CKPT" --selection oracle_label \
  --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
