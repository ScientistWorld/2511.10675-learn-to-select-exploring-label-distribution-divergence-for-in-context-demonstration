#!/bin/bash
# BETTER variant (more data for the label estimator): the SLM is fine-tuned on the
# 2048-row demonstration pool plus 14336 more SST-2 training rows (16384 total).
# Demonstration pool, candidate pool (30), shots (8), retriever and ICL model unchanged.
# The paper (Table 3) predicts a more accurate SLM gives a more accurate ICL result.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-extra-train 14336 \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
