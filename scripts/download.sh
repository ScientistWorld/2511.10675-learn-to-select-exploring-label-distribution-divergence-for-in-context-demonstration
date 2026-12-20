#!/bin/bash
# Download all data and models needed for this environment (idempotent: files
# that already exist are kept). Run on a node with internet before any job.
#
# Data:   SST-2 sentence-level splits from the HuggingFace dataset SetFit/sst2
#         (demonstration pool, development split with labels, test inputs
#         without labels; the hidden-test labels ship only in eval/test/).
# Models (HuggingFace Hub):
#   core   Qwen/Qwen2.5-1.5B-Instruct (pinned revision; the evaluator's fixed
#          inference model, hash-checked), Alibaba-NLP/gte-base-en-v1.5 (+ its
#          Alibaba-NLP/new-impl code), FacebookAI/roberta-base
#   extras microsoft/deberta-v3-base, FacebookAI/roberta-large,
#          prajjwal1/bert-tiny, Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-3B-Instruct
#          (used only by the hardening variants / diagnostics)
#
# Estimated download size: core ~4.5 GB, extras ~9 GB more.
#   bash scripts/download.sh               # core + extras
#   bash scripts/download.sh --core-only   # what the reference and the evaluator need

set -e

cd /home/user

mkdir -p data/downloads
python data/download_assets.py --root data/downloads "$@"
