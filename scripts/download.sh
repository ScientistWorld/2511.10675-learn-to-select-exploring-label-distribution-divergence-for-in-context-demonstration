#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~1.0 GB
# Estimated disk usage after extraction: ~1.2 GB
#
# Fetches GLUE/SST-2 plus open HuggingFace models:
# sentence-transformers/all-MiniLM-L6-v2, prajjwal1/bert-tiny,
# FacebookAI/roberta-base, and google/flan-t5-small. This must be run on a node
# with internet before jobs.

set -e

cd /home/user

mkdir -p data/downloads
python data/download_assets.py --root data/downloads
