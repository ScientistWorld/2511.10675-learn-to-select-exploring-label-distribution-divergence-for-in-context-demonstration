# Evaluation

## Metrics

The primary metric is classification accuracy in percent:

`100 * correct_predictions / evaluated_examples`

Higher accuracy is better. The evaluator also records balanced accuracy and macro-F1 to catch label-imbalance shortcuts. Resource constraints are recorded through the declared number of in-context demonstrations, the number of selected indices actually emitted per prediction, duplicate selected-index rate, and the declared candidate-pool budget. Lower resource usage is better when classification quality is unchanged.

## Baselines and Targets

The core benchmark is SST-2 binary sentiment classification under an 8-shot prompt budget. A method must select labeled examples from the provided training pool for each evaluated input, then produce prediction artifacts for the fixed prompt-based classifier. Reference values in `scoring/reference.json` include a simple random selector, a similarity-based selector, the reproduced paper method, and a component-removal variant for context. The scaled gym fixes the data subset, inference model, shot budget, and candidate-pool budget so improvements measure selector quality rather than resource scaling.

## Evaluation Protocol

Methods must write prediction artifacts to `outputs/sst2_core/*.jsonl` with `label`, `prediction`, and `selected_indices` fields. Each evaluated output directory must also contain `metadata.json` with `experiment`, `shots`, and `candidate_pool_size` fields. An optional `auxiliary_validation_accuracy` field may be reported for diagnostics; the legacy reproduced artifacts use the equivalent key `slm_validation_accuracy`. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`; it does not import or run solution code. The reproduced run uses a fixed random seed and a scaled subset of SST-2 validation for tractability.
