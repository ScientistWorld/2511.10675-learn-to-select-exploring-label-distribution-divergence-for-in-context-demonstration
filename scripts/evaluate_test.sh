#!/bin/bash
# Hidden-test evaluation (run with no arguments).
#
# Scores every selector artifact in outputs/sst2_core/*.jsonl on the held-out
# test inputs (the main entry topk_l2d is always reported, with worst values
# when it is missing or invalid). The evaluator rebuilds every prompt from the
# submitted demonstration indices, runs the fixed, hash-checked inference
# model itself and compares with answers that live only in eval/test/.
# Writes scoring/scores_test.json (worst values first, so a crash or an
# invalid submission can never leave a better score behind).

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p scoring

python eval/test/evaluate.py "$@"
