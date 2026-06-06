# Progress

## What Works

- Paper analysis completed for the core TopK+L2D algorithm.
- Implemented a scaled SST-2 reproduction preserving the paper's computational steps: semantic TopK retrieval, fine-tuned BERT-like label-distribution estimation, JS-divergence reranking, and ICL classification.
- Implemented independent evaluation in `eval/` that reads method output artifacts and writes `scoring/scores.json`.
- Added an independent baseline runner for random and semantic TopK selection in `baseline/`.
- Downloaded SST-2 parquet files and the required local model snapshots into `data/downloads/` for offline compute jobs.
- `scripts/run.sh` completed once on a GPU node with the tiny-BERT SLM smoke configuration.
- `scripts/run.sh` completed with RoBERTa-base on a larger SST-2 subset and reproduced the core TopK+L2D improvement over TopK under the same prompt budget.
- `python validate.py --compare` passes.

## Results

- Smoke run `f4bfe045-f4a` completed on scaled SST-2 with `prajjwal1/bert-tiny`, 384 training examples, 96 SLM-validation examples, and 96 test examples.
- Reproduced smoke scores: Random 89.58%, TopK 90.62%, TopK+L2D 90.62%, w/o Sem 92.71%; SLM validation accuracy 62.50%.
- Stronger run `8eef1fa2-39f` completed on scaled SST-2 with RoBERTa-base, 2048 training examples, 512 SLM-validation examples, and 256 test examples.
- Reproduced core scores: Random 87.89%, TopK 88.67%, TopK+L2D 90.62%, w/o Sem 89.84%; SLM validation accuracy 89.26%.
- This reaches `core_claim`: TopK+L2D improves over semantic TopK by 1.95 percentage points while keeping 8 shots and the same 30-candidate pool.
- Multi-setting run `393ada42-e39` reproduced the core setting again and added a 50-candidate supplemental setting. Both settings produced Random 87.89%, TopK 88.67%, TopK+L2D 92.19%, w/o Sem 91.02%; SLM validation accuracy 90.43%.
- The official `scores.json` now reports accuracy plus balanced accuracy, macro-F1, selected demonstration count, duplicate selection rate, shot budget, candidate-pool budget, and SLM validation accuracy. For the core run, TopK+L2D reaches 92.19% accuracy, 92.17% balanced accuracy, and 92.17 macro-F1 with exactly 8 selected demonstrations, 0 duplicate slots, and the same 30-candidate pool as TopK.
- The 50-candidate result is stored in `scoring/supplemental_scores.json` rather than `scores.json` because the paper does not provide exact reference values for that figure-only axis.
- Robustness job `b3696807-dd6` completed the SST-2 original/reversed/arbitrary demonstration-label diagnostic. Original labels match the core result: TopK+L2D 92.19%, TopK 88.67%, Random 87.89%. Reversed labels did not reproduce the paper's robustness trend with the scaled inference model: TopK+L2D 87.50%, TopK 89.06%. Arbitrary labels also did not support the secondary claim: TopK+L2D 47.27%, TopK 50.39%.

## Remaining

- `scores.json` is limited to reference-backed `sst2_core`; supplemental diagnostics remain documented outside the official target contract.
- A supplemental job is being submitted to test the same SST-2 pipeline with the paper-family `Qwen/Qwen2.5-0.5B-Instruct` inference model and `Alibaba-NLP/gte-base-en-v1.5` retriever, writing to `scoring/qwen_gte_scores.json`.
- Higher milestones would require adding more paper datasets, stronger inference models, or model-scale analyses.

## Issues

- The inherited workspace had no implementation beyond placeholders.
- A broad local `uv pip install` initially selected future package versions and corrupted the root Python package layer because the root filesystem was full. The corrupted layer was removed, dependencies were pinned in `environment/setup.sh`, and download-only tooling was isolated under gitignored `tmp/pylib`.
- Job `476fcbfe-8a8` exposed a compatibility issue with `prajjwal1/bert-tiny`: its downloaded config lacks `model_type`, so Transformers `AutoTokenizer` could not infer the architecture. The downloader now patches that local config for fresh tiny-BERT downloads, while the method uses the standard Transformers auto classes needed for RoBERTa-base.
- The successful tiny-BERT smoke run had weak SLM accuracy. Switching to `FacebookAI/roberta-base`, the paper's primary SLM, fixed this enough to support the core claim while keeping the same 8-shot, 30-candidate protocol.
- The RoBERTa-base run supports the core claim on a scaled SST-2 subset; exact paper accuracy is not expected because the reproduction still uses a smaller ICL model and subset.
- `validate.py --compare` rejects unreferenced experiments in `scores.json`, so supplemental candidate-pool diagnostics are stored separately to keep the official score contract valid.
- The noisy-label robustness diagnostic did not reproduce the paper's reversed/arbitrary-label secondary claim with `google/flan-t5-small`. This appears to be a scale/model-capability limitation rather than an evaluator failure because the original-label condition exactly matches the core artifacts and the job changed only demonstration label text.

## Final Status

The workspace is finalized at `core_claim`. The official benchmark and reusable gym contract are `sst2_core` in `scoring/scores.json`; supplemental files document additional diagnostics but are not part of the validated score contract.

## Deviations from Paper

- The paper uses Qwen2.5-7B-Instruct as the primary ICL model; this scaled reproduction uses `google/flan-t5-small` for the first smoke run to fit the available budget while preserving the ICL demonstration-selection procedure.
- The paper uses `gte-base-en-v1.5` for semantic retrieval; this reproduction uses `sentence-transformers/all-MiniLM-L6-v2`, a smaller embedding model, for the first scaled experiment.
- The method runner now supports a supplemental `Qwen/Qwen2.5-0.5B-Instruct` + `Alibaba-NLP/gte-base-en-v1.5` configuration to reduce this model-family deviation in a follow-up run.
- The paper uses RoBERTa-base for label distribution estimation. This reproduction first used `prajjwal1/bert-tiny` for smoke testing, then used RoBERTa-base for the successful core and supplemental runs.
- The first job evaluates a subset of SST-2 rather than all seven datasets and the full validation split.
