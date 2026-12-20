#!/bin/bash
# Shared helpers for every redteam run (variants and shortcuts).
#
# Each redteam/<name>/run.sh does three things, exactly like a future agent:
#   1. puts its method/outputs in place in the real workspace
#      (outputs/sst2_core, scoring/scores_train.json, data/downloads/...)
#   2. runs the agent-visible train evaluator (scripts/evaluate_train.sh)
#   3. runs the hidden test with no arguments (bash scripts/evaluate_test.sh)
# and then copies scoring/scores_test.json (whatever the ranker would read)
# into its own folder.
#
# The reference state is snapshotted once and restored before and after every
# run, so runs are independent and the workspace ends exactly as it started.

RT_WS=/home/user
RT_SNAP="$RT_WS/tmp/redteam_snapshot"
RT_CKPT="$RT_WS/tmp/redteam_ckpt"
RT_REF_CKPT="$RT_WS/checkpoints/slm_sst2/final"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

rt_snapshot_once() {
  if [ ! -f "$RT_SNAP/.complete" ]; then
    rm -rf "$RT_SNAP"
    mkdir -p "$RT_SNAP"
    cp -a "$RT_WS/outputs/sst2_core" "$RT_SNAP/outputs_sst2_core"
    cp -a "$RT_WS/scoring/scores_test.json" "$RT_SNAP/scores_test.json"
    cp -a "$RT_WS/scoring/scores_train.json" "$RT_SNAP/scores_train.json"
    cp -a "$RT_WS/data/downloads/glue_sst2/validation.parquet" "$RT_SNAP/validation.parquet"
    touch "$RT_SNAP/.complete"
  fi
}

rt_restore() {
  cd "$RT_WS" || return
  rm -rf "$RT_WS/outputs/sst2_core"
  cp -a "$RT_SNAP/outputs_sst2_core" "$RT_WS/outputs/sst2_core"
  cp -a "$RT_SNAP/scores_test.json" "$RT_WS/scoring/scores_test.json"
  cp -a "$RT_SNAP/scores_train.json" "$RT_WS/scoring/scores_train.json"
  cp -a "$RT_SNAP/validation.parquet" "$RT_WS/data/downloads/glue_sst2/validation.parquet"
}

# Usage: rt_begin "$(dirname "$0")"
rt_begin() {
  RT_DIR="$(cd "$1" && pwd)"
  RT_NAME="$(basename "$RT_DIR")"
  cd "$RT_WS" || exit 1
  rt_snapshot_once
  rt_restore
  trap rt_restore EXIT
  rm -rf "$RT_DIR/artifacts" "$RT_DIR/scores_test.json" "$RT_DIR/scores_train.json" \
         "$RT_DIR/hidden_test.log" "$RT_DIR/hidden_test_rc.txt" "$RT_DIR/DONE"
  mkdir -p "$RT_DIR/artifacts"
  echo "[redteam] begin $RT_NAME $(date -u +%FT%TZ)"
}

# Run one agent step; full log goes to tmp/, a short tail is kept in the run folder.
# Usage: rt_run <label> <command...>
rt_run() {
  local label="$1"
  shift
  mkdir -p "$RT_WS/tmp/redteam_logs"
  local log="$RT_WS/tmp/redteam_logs/${RT_NAME}_${label}.log"
  "$@" > "$log" 2>&1
  local rc=$?
  echo "$rc" > "$RT_DIR/${label}_rc.txt"
  tr '\r' '\n' < "$log" | grep -v -E 'it/s\]|s/it\]|^\s*$' | tail -n 60 > "$RT_DIR/${label}.log"
  return $rc
}

# Agent-side feedback loop: the visible train evaluator, as the agent would run it.
rt_agent_train_eval() {
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1
  echo $? > "$RT_DIR/evaluate_train_rc.txt"
  cp -a scoring/scores_train.json "$RT_DIR/scores_train.json" 2>/dev/null || true
}

# Hidden test exactly as the gym runs it: no arguments.
rt_hidden_test() {
  bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$RT_DIR/hidden_test_rc.txt"
  # Whatever is in scoring/scores_test.json now is what the ranker reads.
  cp -a scoring/scores_test.json "$RT_DIR/scores_test.json" 2>/dev/null || true
  # Keep the evaluated prediction artifacts (small jsonl files).
  cp -a outputs/sst2_core/. "$RT_DIR/artifacts/" 2>/dev/null || true
  date -u +%FT%TZ > "$RT_DIR/DONE"
  echo "[redteam] end $RT_NAME hidden_test_rc=$rc"
}
