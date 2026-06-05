# Progress

## What Works

- Paper analysis completed for the core TopK+L2D algorithm.
- Implemented a scaled SST-2 reproduction preserving the paper's computational steps: semantic TopK retrieval, fine-tuned BERT-like label-distribution estimation, JS-divergence reranking, and ICL classification.
- Implemented independent evaluation in `eval/` that reads method output artifacts and writes `scoring/scores.json`.
- Downloaded SST-2 parquet files and the required local model snapshots into `data/downloads/` for offline compute jobs.
- `python validate.py --reference-only` passes.

## Results

- No reproduced scores yet. Job `476fcbfe-8a8` failed during SLM initialization before training or evaluation artifacts were produced.

## Remaining

- Retry `scripts/run.sh` on a GPU node after the SLM loader fix.
- Inspect `scoring/scores.json` after the job completes.
- If TopK+L2D does not beat the baselines, adjust scale or hyperparameters while preserving the paper's procedure.

## Issues

- The inherited workspace had no implementation beyond placeholders.
- A broad local `uv pip install` initially selected future package versions and corrupted the root Python package layer because the root filesystem was full. The corrupted layer was removed, dependencies were pinned in `environment/setup.sh`, and download-only tooling was isolated under gitignored `tmp/pylib`.
- Job `476fcbfe-8a8` exposed a compatibility issue with `prajjwal1/bert-tiny`: its downloaded config lacks `model_type`, so Transformers `AutoTokenizer` could not infer the architecture. The method now uses explicit BERT tokenizer/model classes for the SLM, and the downloader patches the local config with `model_type: bert` for fresh downloads.

## Deviations from Paper

- The paper uses Qwen2.5-7B-Instruct as the primary ICL model; this scaled reproduction uses `google/flan-t5-small` for the first smoke run to fit the available budget while preserving the ICL demonstration-selection procedure.
- The paper uses `gte-base-en-v1.5` for semantic retrieval; this reproduction uses `sentence-transformers/all-MiniLM-L6-v2`, a smaller embedding model, for the first scaled experiment.
- The paper uses RoBERTa-base for label distribution estimation; this reproduction uses `prajjwal1/bert-tiny`, a BERT-like model, for the first scaled experiment.
- The first job evaluates a subset of SST-2 rather than all seven datasets and the full validation split.
