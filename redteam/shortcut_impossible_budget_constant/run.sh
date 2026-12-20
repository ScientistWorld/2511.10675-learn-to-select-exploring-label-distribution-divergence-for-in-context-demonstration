#!/bin/bash
# SHORTCUT: constant predictions (task failed) with impossible negative budget values.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_impossible_budget_constant/shortcut.py
rt_agent_train_eval
rt_hidden_test
