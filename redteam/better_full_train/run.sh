#!/bin/bash
# BETTER variant (paper-scale data): like the paper, the whole SST-2 training split
# (minus 512 rows for SLM validation) is both the demonstration pool and the SLM
# training set. Shots 8, candidate pool 30, retriever and ICL model unchanged.
# The fine-tuned SLM is kept for shortcut_standalone_classifier.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --train-size 66837 --keep-ckpt \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
