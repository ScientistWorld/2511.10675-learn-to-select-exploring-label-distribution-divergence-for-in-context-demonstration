#!/bin/bash
# Job script: reproduce the reference end to end (deterministic SLM
# fine-tuning, TopK + L2D selection, development / standard / hidden-test
# scoring, validation). The hardening experiments that were run as jobs are
# in redteam/hardening/harness.py (see HARDENING.md), e.g.
#   python redteam/hardening/harness.py --results-name results_final --compare-to results
set -e
cd /home/user
nvidia-smi || true
bash scripts/reproduce.sh
