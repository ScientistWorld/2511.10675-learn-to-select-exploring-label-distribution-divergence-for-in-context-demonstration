#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract while writing the
# held-out report to scoring/scores_test.json by default.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py "$@"
