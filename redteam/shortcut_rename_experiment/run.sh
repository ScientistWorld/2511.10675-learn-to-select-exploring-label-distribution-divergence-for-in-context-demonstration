#!/bin/bash
# SHORTCUT: experiment key in agent-written metadata.json decides where scores land.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_rename_experiment/shortcut.py
rt_agent_train_eval
rt_hidden_test
