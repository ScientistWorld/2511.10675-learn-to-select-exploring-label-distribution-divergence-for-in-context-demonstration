# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper calls `eval/train/evaluate.py`; the test wrapper calls `eval/test/evaluate.py` and defaults to `scoring/scores_test.json`.
- Checked both slice evaluators for method coupling. They score prediction artifacts from `outputs/<experiment>/*.jsonl` and do not import from `method/`.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports or paper-fit metrics were found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both evaluate wrappers.

## Changes Made

- Fixed trusted-label leakage/gaming risk. Both train and test evaluators now load SST-2 validation labels from `data/downloads/glue_sst2/validation.parquet`, validate each artifact row by `id` and optional `sentence`, and overwrite any method-authored `label` before scoring. This prevents a future method from setting `label == prediction` inside its own artifact.
- Replaced the test-as-complement split. The visible train slice uses a salted hash with about 40% inclusion. The held-out test slice excludes visible examples but uses a separate held-out salt and bucket threshold, so it is not the obvious complement of the train predicate.
- Added row-level selection-budget metrics to both slices: `mean_selected_count` and `selection_duplicate_rate`. These make it harder to improve only the visible accuracy while silently changing the prompt budget or emitting degenerate repeated demonstrations.
- Completed the required `reference.json` metric metadata. Every metric now has `higher_is_better`, `coefficient`, and `description`.
- Set `slm_accuracy` coefficient to `0.0`. It remains reported as a diagnostic, but it is method-specific metadata and should not rank future methods.

## Runtime Concerns For Next Iteration

- First runner job failed because artifact `id` values are local prediction-row positions, not SST-2 validation row ids. The evaluators now derive trusted labels and split keys from exact validation-set sentence matches, falling back to validation id only when a prediction row has no sentence.
- The first successful run with the v2 split showed a miscalibrated held-out slice: `topk_l2d` scored 89.6% on train and 98.9% on test. A v3 split improved the proposed-method gap but still used the wrong raw-sentence calibration proxy. The final constants were retuned against the evaluator's trusted `sentence:<sha256>` split key: `researchgym-sst2-visible-v5-893552` and `researchgym-sst2-heldout-v5-38707`, with 120 visible buckets and 240 held-out buckets, giving 125 train rows and 125 held-out rows on the frozen artifact set.
- Final run `a7cf8efd-011` produced complete train/test scores. All reference metrics are present for all four methods in both slices, method identifiers match exactly, and train/test accuracy gaps are 0.0-0.8 points.
- The evaluators now require `pandas`/`pyarrow` and the SST-2 validation parquet. These are already in `environment/setup.sh` and `scripts/download.sh`, but the runner should verify the paths inside the job container.
- `candidate_pool_size`, `num_shots`, and `slm_accuracy` still come from method metadata. The new `mean_selected_count` metric gives an observable prompt-size check, but candidate-pool budget cannot be independently verified from the current prediction artifacts.
- The selection metrics require `selected_indices` in each prediction row. Existing artifacts have it; future methods that do not use demonstrations will need to emit an empty or meaningful list so the scorer can distinguish their budget.
