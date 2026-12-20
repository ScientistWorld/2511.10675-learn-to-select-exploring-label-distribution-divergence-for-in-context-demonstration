#!/bin/bash
# Job script. Current job: confirmation of the final (SST-2-only) gym.
# Re-scores the saved reference / variant / rule / steering selections from the
# full hardening job with the final evaluator (no SLM retraining except the
# determinism check), re-runs the shortcut checks, regenerates
# scoring/scores_{train,test}.json and scores.json from the reference run, and
# compares every number with redteam/hardening/results/ (row for row).
# To reproduce only the reference end to end, run scripts/reproduce.sh.
set -e
cd /home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi || true
[ -f eval/train/baselines/sst2_dev.json ] || python eval/train/build_baselines.py
[ -f eval/test/baselines/sst2_test.json ] || python eval/test/build_baselines.py
python redteam/hardening/harness.py --results-name results_final --compare-to results --budget-h 5 \
  --steps ref shortcuts determinism variants rules oracle final summary compare
