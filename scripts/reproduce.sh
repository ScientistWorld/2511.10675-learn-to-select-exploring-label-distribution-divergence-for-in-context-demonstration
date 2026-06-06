#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction for the validated core gym target.

set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python method/run_l2d_sst2.py \
  --experiment-name sst2_core \
  --output-dir outputs/sst2_core \
  --train-size 2048 \
  --slm-val-size 512 \
  --test-size 256 \
  --slm-epochs 2.0 \
  --shots 8 \
  --candidates 30 \
  --alpha 0.5 \
  --batch-size 16 \
  --slm-model-name slm_roberta_base \
  --embedding-model-name embedding_model \
  --icl-model-name icl_model \
  --icl-model-type seq2seq

bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json
bash scripts/evaluate_train.sh --output-dir outputs/sst2_core --scores scoring/scores_train.json
bash scripts/evaluate_test.sh --output-dir outputs/sst2_core --scores scoring/scores_test.json
python validate.py --compare
