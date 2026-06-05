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
