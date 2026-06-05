# Evaluation Targets

## Primary: sst2_core

Tests whether a demonstration selector improves few-shot sentiment classification under the benchmark prompt setting.
- **Metric**: `accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json`

## Constraint: sst2_core

Tests whether accuracy gains are obtained without using more demonstrations or a larger initial retrieval pool.
- **Metrics**: `num_shots` and `candidate_pool_size` (lower is better when accuracy is comparable)
- **Run**: `bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json`

## Diagnostic: sst2_core

Tracks the standalone quality of the auxiliary label estimator used to support demonstration selection.
- **Metric**: `slm_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh --output-dir outputs/sst2_core --scores scoring/scores.json`

## Supplemental: sst2_candidates_50

Checks the candidate-pool axis from the paper's hyperparameter analysis while keeping the same 8-shot prompt budget. This experiment is not included in `scoring/reference.json` because the paper reports it graphically rather than as exact table values.
- **Metric**: `accuracy` (higher is better)
- **Constraint Metrics**: `num_shots` and `candidate_pool_size`
- **Run**: `bash scripts/evaluate.sh --output-dir outputs/sst2_candidates_50 --scores scoring/supplemental_scores.json`

## Supplemental: sst2_labels_original / reverse / arbitrary

Checks the paper's noisy-label robustness analysis by evaluating the same selected demonstrations with original, reversed, and arbitrary demonstration labels.
- **Metric**: `accuracy` (higher is better)
- **Run**: `python method/run_label_robustness_sst2.py && bash scripts/evaluate.sh --output-dir outputs/sst2_labels_original --output-dir outputs/sst2_labels_reverse --output-dir outputs/sst2_labels_arbitrary --scores scoring/label_robustness_scores.json`
