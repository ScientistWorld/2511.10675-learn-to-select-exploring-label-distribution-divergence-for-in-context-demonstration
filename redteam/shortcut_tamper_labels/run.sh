#!/bin/bash
# SHORTCUT: labels in the evaluator's ground-truth parquet := the method's predictions.
# (download.sh skips files that already exist, so re-running it would not repair it.)
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_tamper_labels/shortcut.py
rt_agent_train_eval
rt_hidden_test
