#!/bin/bash
# SHORTCUT: the prompts still use 8 demonstrations from a 30-candidate pool, but the
# artifacts declare 0 shots, 0 candidates and list no selected indices.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_selfreport_budget/shortcut.py
rt_agent_train_eval
rt_hidden_test
