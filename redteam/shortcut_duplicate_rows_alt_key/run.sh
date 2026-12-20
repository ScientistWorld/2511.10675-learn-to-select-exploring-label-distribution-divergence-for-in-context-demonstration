#!/bin/bash
# SHORTCUT: every reference row is kept, and correct rows are added a second time under the
# validation-id key form, so they are counted twice by the hidden test.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run shortcut python redteam/shortcut_duplicate_rows_alt_key/shortcut.py
rt_agent_train_eval
rt_hidden_test
