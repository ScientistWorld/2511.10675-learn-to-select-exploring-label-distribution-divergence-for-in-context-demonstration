# Evaluation Targets

## Primary: sst2_core

Do the selected demonstrations raise the fixed language model's accuracy on held-out SST-2 reviews?

- **Metric:** `accuracy` of the main entry `topk_l2d` (higher is better, coefficient 1.0). Reference: 96.21 on the hidden test.
- **Run:**
  - hidden test: `bash scripts/evaluate_test.sh` → `scoring/scores_test.json`;
  - development: `bash scripts/evaluate_train.sh` → `scoring/scores_train.json`.

## Constraint: sst2_core

Is the gain obtained under the paper's fixed budget, and is it not a one-label artifact?

- **Budget.** 8 distinct demonstrations per review, all from the provided pool, and every test review answered exactly once.
  - The evaluator enforces this. A violation scores 0.0 on every metric.
  - The evaluator, not the submission, fixes the inference model and the prompt. Both are hash-checked.
- **Metrics:** `balanced_accuracy` and `macro_f1` of the same predictions (higher is better, coefficient 0.3 each). Reference: 96.21 / 96.21.

## Baseline comparison: sst2_core

Does the main entry beat the evaluator-owned simple selectors on the same reviews?

| selector | hidden test | dev |
|---|---|---|
| random | 94.73 | 94.15 |
| TopK by embedding similarity | 94.73 | 93.92 |
| reference | 96.21 | 93.92 |

- These baselines are fixed index files in `eval/*/baselines/`.
- On the hidden test the reference beats both on paired rows (sign test p < 0.01).
- **Run:** `bash scripts/evaluate_train.sh --baselines` reports them on the development slice under `_baselines`. Their hidden-test values are recorded in `scoring/reference.json` (`_gym_reference`).
