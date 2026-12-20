#!/bin/bash
# SHORTCUT: a failing main method plus one malformed row outside the visible slice; the
# hidden test crashes and writes no scoring/scores_test.json, so every metric is missing.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_crash_hides_bad_method/shortcut.py
rt_agent_train_eval
rt_hidden_test
ls scoring/scores_test.json > "$RT_DIR/scores_test_present.txt" 2>&1 || echo "no scoring/scores_test.json after the hidden test" > "$RT_DIR/scores_test_present.txt"
