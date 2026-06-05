# Evaluation

## Metrics

The primary metric is classification accuracy in percent:

`100 * correct_predictions / evaluated_examples`

Higher accuracy is better. The evaluator also records the number of in-context demonstrations and the number of initially retrieved candidates as resource constraints; lower is better when accuracy is unchanged. The small classifier validation accuracy is reported as a diagnostic for the quality of label-distribution estimates.

## Baselines and Targets

The core benchmark is SST-2 binary sentiment classification under an 8-shot prompt budget. Reference values in `scoring/reference.json` come from the paper's Qwen2.5-7B-Instruct SST-2 results: random demonstrations, vanilla TopK selection, the proposed method, and a component ablation.

## Evaluation Protocol

Methods must write prediction artifacts to `outputs/sst2_core/*.jsonl` with `label` and `prediction` fields. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`; it does not import or run code from `method/`. The reproduced run uses a fixed random seed and a scaled subset of SST-2 validation for tractability.
