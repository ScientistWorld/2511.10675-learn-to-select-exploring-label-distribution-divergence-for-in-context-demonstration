#!/bin/bash
# BETTER variant (in bounds): the reference TopK+L2D selector with the official 2048-row
# demonstration pool, 8 shots, 30 candidates, MiniLM retriever and flan-t5-small, but the
# RoBERTa-base SLM is fine-tuned on the full SST-2 training split (66837 rows; val 512 as
# official). Reuses the SLM trained by pop_better_fullslm (same data, same seed): only the
# evaluated rows differ, which do not affect SLM training.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-checkpoint "$RT_CKPT/fullslm/final" \
  --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
