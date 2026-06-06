# Verification Report

## Initial Assessment

The workspace already had a credible `core_claim` reproduction of the paper's SST-2 setting. The method implementation preserves the paper's computational procedure at scaled resource level: semantic candidate retrieval, a fine-tuned small classifier for label-probability estimates, divergence-based reranking, and fixed-budget in-context classification. The official `scoring/scores.json` shows the reproduced selector improving over random and similarity-only baselines while keeping the same 8-shot and 30-candidate constraints.

## Issues Found

- Minor: `briefing/evaluation.md` named the reproduced paper method and a component-removal variant in a method-agnostic file.
- Minor: `scripts/reproduce.sh` delegated to `scripts/run.sh`, while `scripts/run.sh` had been changed for a supplemental Qwen/GTE job rather than the validated `sst2_core` reproduction.
- Minor: `environment/setup.sh` relied on `huggingface-hub` transitively even though `scripts/download.sh` calls a downloader script that imports it directly.
- Cosmetic: a generated root `__pycache__/` directory was present.

## Fixes Applied

- Reworded `briefing/evaluation.md` to describe selector baselines and artifact requirements without naming the paper method.
- Restored `scripts/reproduce.sh` to run the official `sst2_core` configuration end to end, including evaluation and validation, and made `scripts/run.sh` call it.
- Added `huggingface-hub==0.26.5` explicitly to `environment/setup.sh`.
- Removed the generated root `__pycache__/`.

## Final Judgment

The workspace is ready to serve as a research gym. In improve mode, future agents can inspect the method and try to improve the selector. In from-scratch mode, the strict problem/evaluation/experiment docs describe the task and output contract without exposing the paper's algorithm. The evaluator is artifact-only, `eval/` and `data/` do not import from `method/`, and train/test slice artifacts are wired and structurally validated.

Validation performed:
- `curl -I -L --max-time 15` returned HTTP 200 for all explicit dataset URLs and HuggingFace model/repo sources used by the downloader.
- No symlinks were found under `data/downloads/`.
- No committed `shared/` references were found in method/eval/baseline/scripts/data/briefing/scoring code paths; the only match was inside an ignored binary container overlay.
- `bash -n scripts/*.sh` and Python compilation for method/eval/baseline/download code passed.
- `bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json` ran successfully.
- `python validate.py --compare` passed.

The train/test evaluators were inspected and are artifact-only, method-independent, and discover method artifacts rather than hardcoding one method. They were not re-run in the login Python because that environment lacks `pandas`; `pandas` is installed by the packaged `environment/setup.sh`, and existing `scores_train.json` / `scores_test.json` pass structural validation.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled SST-2-only reproduction with a smaller fixed inference model than the paper's Qwen2.5-7B primary setting.
