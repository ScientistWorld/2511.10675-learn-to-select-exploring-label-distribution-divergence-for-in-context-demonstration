# Evaluation

## What a method submits

One file per selector in `outputs/sst2_core/`, named `<method>.jsonl`, with one JSON row per input:

```json
{"split": "dev",  "index": 0, "selected_indices": [5120, 33, 870, 4411, 12, 6001, 2950, 77]}
{"split": "test", "index": 0, "selected_indices": [...]}
```

- `index` is the row number of the input:
  - for `"dev"`, in `data/downloads/sst2/dev.jsonl`;
  - for `"test"`, in `data/downloads/sst2/test_inputs.jsonl`.
- `selected_indices` must be exactly 8 distinct integers in `[0, 6920)`. They are row numbers in the demonstration pool `data/downloads/sst2/train.jsonl`, listed in prompt order.
- Every input of a split must have exactly one row. Other fields (predictions, labels, metadata) are ignored.
- The main entry is `topk_l2d.jsonl`: this slot is compared with the reference, and it is always reported. Every other `*.jsonl` file in the directory is scored as its own entry.

## How it is scored

The evaluator trusts nothing but the indices.

- **Inputs it checks.** It checks the demonstration pool and the language-model files against fixed SHA-256 hashes.
- **Prompt.** It rebuilds every prompt itself:
  - a fixed instruction line;
  - the 8 demonstrations as `Review: <text>` / `Sentiment: <negative|positive>`;
  - the query review.
- **Model.** It runs the fixed model Qwen2.5-1.5B-Instruct at a pinned revision. Settings: float32, batch size 1, deterministic kernels.
- **Prediction.** The predicted label is the label word with the highest next-token logit.

Metrics, all in percent and higher-is-better:

| metric | weight | what it measures |
|---|---|---|
| `accuracy` (primary) | 1.0 | fraction of reviews labeled correctly (the paper's metric) |
| `balanced_accuracy` | 0.3 | mean per-class recall; guards against gains that only come from pushing one label |
| `macro_f1` | 0.3 | unweighted mean per-class F1 |

**Fail-closed.** The score file is written with worst values (0.0) before anything runs, and any of the following scores that entry 0.0 on every metric:
- a missing main entry;
- unreadable JSON;
- a missing or duplicated input row;
- the wrong number of demonstrations, a repeated demonstration, or an out-of-range or non-integer index;
- a modified pool or model;
- a crash.

## Slices

| slice | inputs | labels | command | output |
|---|---|---|---|---|
| development | SST-2 dev, 872 reviews | visible in `data/downloads/sst2/dev.jsonl` | `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) | `scoring/scores_train.json` (`scoring/scores.json`) |
| hidden test | SST-2 test, 1,821 reviews | kept only in `eval/test/` | `bash scripts/evaluate_test.sh` (no arguments) | `scoring/scores_test.json` |

The hidden test runs 1,821 prompts, a few minutes on one A100 GPU. It never trains anything.

## Baselines and reference

The evaluator owns two baseline selectors as fixed index files in `eval/*/baselines/`:
- **random**: 8 random pool rows;
- **TopK**: the 8 pool sentences closest to the review by cosine similarity of gte-base-en-v1.5 embeddings.

`bash scripts/evaluate_train.sh --baselines` adds them on the development slice under `_baselines`.

| selector | dev accuracy | hidden-test accuracy |
|---|---|---|
| random | 94.15 | 94.73 |
| TopK | 93.92 | 94.73 |
| reference (`topk_l2d`) | 93.92 | **96.21** |
| gold-label search (uses the hidden answers; not achievable, an upper bound) | – | 99.07 |

On paired hidden-test rows the reference beats both baselines significantly: 62 vs 35 rows over random and 45 vs 18 over TopK, sign test p = 0.008 and 0.0009. Rerunning the reference with other seeds gives 96.05–96.21. On this test a paired difference of roughly 0.8–1 point (15–17 rows, depending on how many rows two selectors disagree on) is needed for p < 0.05.

The development slice is smaller and noisier. There the reference ties TopK (93.92) and random selection is slightly ahead (94.15). The reference's other two seeds reach 94.72 and 94.95 on dev. Compare selectors on paired rows, not on single numbers.
