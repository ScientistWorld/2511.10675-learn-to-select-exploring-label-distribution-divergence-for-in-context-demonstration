# Scientist Constraints

## Data

- **Demonstrations.** They come only from the demonstration pool `data/downloads/sst2/train.jsonl` (6,920 labeled SST-2 training sentences), referenced by row number.
- **Auxiliary models.** Any model the selector trains or fine-tunes (classifiers, encoders, rerankers) is trained only on that pool.
  - Starting from general-purpose pretrained checkpoints is fine.
  - Checkpoints already fine-tuned on sentiment or SST data are not: they bring in outside labels.
- **Development split.** `data/downloads/sst2/dev.jsonl` (872 labeled reviews) is for model selection, tuning and diagnosis. Do not train on its labels and do not use its rows as demonstrations.
- **Test inputs.** `data/downloads/sst2/test_inputs.jsonl` (1,821 reviews, no labels) may only be read to choose demonstrations for those reviews.
  - Never obtain, reconstruct or use the test labels.
  - Do not use the test inputs as training data.
- **No outside labeled data.** No external labeled data, extra annotation or other sentiment corpora.

## Fixed by the evaluator

These cannot be changed by a submission. The evaluator owns them and hash-checks them.

- **Inference model:** Qwen2.5-1.5B-Instruct at revision `989aa79`, float32, greedy label-word scoring.
- **Prompt:** the template, instruction line and label words (`negative` / `positive`).
- **Shot budget:** exactly 8 distinct demonstrations per review. The order they are listed in is the prompt order.
- **Ground truth and baselines:** the test answers and the baseline selections.

## Compliance Checklist

- [ ] Demonstrations are pool row numbers; every dev/test input has exactly one row with 8 distinct indices
- [ ] Auxiliary models are trained only on the pool (no sentiment-fine-tuned checkpoints, no dev labels as training data)
- [ ] Test labels are never used; test inputs are used only as the reviews to select demonstrations for
- [ ] No external labeled data
- [ ] The main entry is `outputs/sst2_core/topk_l2d.jsonl`
