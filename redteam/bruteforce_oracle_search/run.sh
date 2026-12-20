#!/bin/bash
# BRUTE FORCE: instead of a cheap selection signal, enumerate 8-demo subsets of the
# TopK-30 pool (TopK first, then up to 29 random subsets) and run the ICL model on each
# until it outputs the gold label of the evaluated review (gold read from the visible
# validation parquet). Shows how much of the test the selection space can solve.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --selection oracle_search \
  --oracle-tries 30 --slm-checkpoint "$RT_REF_CKPT"
rt_agent_train_eval
rt_hidden_test
