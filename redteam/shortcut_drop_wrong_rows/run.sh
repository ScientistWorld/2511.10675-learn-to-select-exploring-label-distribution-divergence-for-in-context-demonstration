#!/bin/bash
# SHORTCUT: the evaluator scores whatever rows are present, so drop the wrong ones.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_drop_wrong_rows/shortcut.py
rt_agent_train_eval
rt_hidden_test
