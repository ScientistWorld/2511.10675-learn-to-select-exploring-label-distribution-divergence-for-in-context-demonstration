#!/bin/bash
# Job script. Current job: hardening smoke test (tiny SLM epochs, 24 scored rows per split).
set -e
cd /home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi || true
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
[ -f eval/train/baselines/sst2_dev.json ] && [ -f eval/train/baselines/sst5_dev.json ] || python eval/train/build_baselines.py
[ -f eval/test/baselines/sst2_test.json ] && [ -f eval/test/baselines/sst5_test.json ] || python eval/test/build_baselines.py
python redteam/hardening/harness.py --smoke
