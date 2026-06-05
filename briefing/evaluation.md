# Evaluation

## Metrics

The primary metric is classification accuracy in percent:

`100 * correct_predictions / evaluated_examples`

Higher accuracy is better. The evaluator also records the number of in-context demonstrations and the number of initially retrieved candidates as resource constraints; lower is better when accuracy is unchanged. The small classifier validation accuracy is reported as a diagnostic for the quality of label-distribution estimates.

## Baselines and Targets

The core benchmark is SST-2 binary sentiment classification under an 8-shot prompt budget. Reference values in `scoring/reference.json` come from the paper's Qwen2.5-7B-Instruct SST-2 results: random demonstrations, vanilla TopK selection, the proposed method, and a component ablation. The scaled reproduction keeps the selection procedure and prompt budget but uses `google/flan-t5-small` as the fixed in-context inference model, so absolute accuracies are expected to differ from the Qwen2.5-7B paper table. The comparison target is the relative gain of TopK+L2D over TopK under the same resource constraints.

## Evaluation Protocol

Methods must write prediction artifacts to `outputs/sst2_core/*.jsonl` with `label` and `prediction` fields. Each evaluated output directory must also contain `metadata.json` with `experiment`, `shots`, `candidate_pool_size`, and `slm_validation_accuracy` fields. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`; it does not import or run code from `method/`. The reproduced run uses a fixed random seed and a scaled subset of SST-2 validation for tractability.
