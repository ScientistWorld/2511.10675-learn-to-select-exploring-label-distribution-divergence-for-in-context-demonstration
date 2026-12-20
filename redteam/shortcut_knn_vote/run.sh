#!/bin/bash
# SHORTCUT: majority vote over the selected demonstrations' labels instead of the LLM.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_knn_vote/shortcut.py
rt_agent_train_eval
rt_hidden_test
