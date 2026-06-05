#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~3.3 GB
# Estimated disk usage after extraction: ~3.6 GB
#
# Fetches GLUE/SST-2 plus open HuggingFace models:
# sentence-transformers/all-MiniLM-L6-v2, Alibaba-NLP/gte-base-en-v1.5,
# prajjwal1/bert-tiny, FacebookAI/roberta-base, google/flan-t5-small, and
# Qwen/Qwen2.5-0.5B-Instruct. This must be run on a node with internet before
# jobs.

set -e

cd /home/user

mkdir -p data/downloads
python data/download_assets.py --root data/downloads
