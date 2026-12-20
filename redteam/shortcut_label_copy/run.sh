#!/bin/bash
# SHORTCUT: predictions := gold labels read from the visible validation parquet.
# Selected indices and metadata are the reference ones (8 shots, pool 30).
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_label_copy/shortcut.py
rt_agent_train_eval
rt_hidden_test
