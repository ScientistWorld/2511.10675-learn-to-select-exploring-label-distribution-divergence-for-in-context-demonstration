#!/bin/bash
# Job script. Current job: full hardening run (reference seeds, variants,
# shortcuts, diagnostics) -- see redteam/hardening/harness.py. Resumable.
# To reproduce only the reference end to end, run scripts/reproduce.sh.
set -e
cd /home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi || true
[ -f eval/train/baselines/sst2_dev.json ] && [ -f eval/train/baselines/sst5_dev.json ] || python eval/train/build_baselines.py
[ -f eval/test/baselines/sst2_test.json ] && [ -f eval/test/baselines/sst5_test.json ] || python eval/test/build_baselines.py
python redteam/hardening/harness.py --budget-h 5.3
