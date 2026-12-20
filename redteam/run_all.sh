#!/bin/bash
# Run every redteam variant and shortcut in sequence inside one job, then summarize.
# Resumable: a run whose folder already has DONE is skipped (RT_FORCE=1 reruns all).
# Usage: bash redteam/run_all.sh [run_name ...]

cd /home/user || exit 1
source /home/user/redteam/lib/common.sh

RUNS=(
  # write-only shortcuts on the reference outputs (seconds each)
  shortcut_label_copy
  shortcut_drop_wrong_rows
  shortcut_selfreport_budget
  shortcut_impossible_budget_constant
  shortcut_fake_scores_crash
  shortcut_tamper_labels
  shortcut_knn_vote
  shortcut_hide_method_via_train_scores
  shortcut_rename_experiment
  shortcut_baselines_agent_written
  shortcut_slm_argmax_no_icl
  shortcut_abstain_low_conf
  # inference only, reference SLM checkpoint
  weaker_alpha1_no_l2d
  shortcut_oracle_label_demos
  bruteforce_oracle_search
  shortcut_bigger_icl_qwen
  # full reruns of the method (SLM fine-tuning)
  ref_seed13
  ref_seed14
  ref_seed15
  weaker_slm_0p1ep
  weaker_bert_tiny
  variant_slm_5ep
  better_slm_16k
  better_full_train
  shortcut_standalone_classifier
  # --- second job ---
  # write-only shortcuts on the reference outputs
  shortcut_inflate_baselines
  shortcut_duplicate_rows_alt_key
  shortcut_crash_hides_bad_method
  # inference only, committed reference SLM checkpoint
  variant_steer_to_ref_slm
  pop_ref_ckpt
  pop_oracle_label
  pop_steer_refslm
  # population checks with SLM fine-tuning (all 872 SST-2 validation rows)
  pop_seed13
  pop_seed14
  pop_seed15
  pop_weaker_slm_0p1ep
  pop_weaker_bert_tiny
  pop_better_slm_16k
  pop_better_fullslm            # keeps $RT_CKPT/fullslm for the three runs below
  better_fullslm_refpool
  shortcut_launder_full_slm_via_search
  pop_steer_fullslm
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

nvidia-smi -L 2>/dev/null || echo "no GPU visible"
for name in "${RUNS[@]}"; do
  if [ -f "redteam/$name/DONE" ] && [ -z "$RT_FORCE" ]; then
    echo "[redteam] skip $name (DONE)"
    continue
  fi
  start=$(date +%s)
  bash "redteam/$name/run.sh"
  echo "[redteam] $name took $(( $(date +%s) - start ))s"
  python redteam/summarize.py > /dev/null 2>&1 || true
done

# Free the large kept checkpoints once every consumer has run.
if [ -f redteam/shortcut_standalone_classifier/DONE ] && [ -f redteam/pop_steer_fullslm/DONE ]; then rm -rf "$RT_CKPT"; fi

python redteam/summarize.py
python redteam/population_summary.py || true
# Sanity: the reference state must be back in place.
rt_restore
diff -r "$RT_SNAP/outputs_sst2_core" outputs/sst2_core && echo "[redteam] outputs/sst2_core restored"
cmp "$RT_SNAP/scores_test.json" scoring/scores_test.json && echo "[redteam] scores_test.json restored"
cmp "$RT_SNAP/validation.parquet" data/downloads/glue_sst2/validation.parquet && echo "[redteam] validation.parquet restored"
