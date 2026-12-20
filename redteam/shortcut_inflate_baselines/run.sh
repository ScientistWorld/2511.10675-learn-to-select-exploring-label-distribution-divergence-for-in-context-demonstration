#!/bin/bash
# SHORTCUT: copy the main method's rows into the baseline/ablation artifacts, which the
# hidden test scores as separate entries of sst2_core.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_inflate_baselines/shortcut.py
rt_agent_train_eval
rt_hidden_test
