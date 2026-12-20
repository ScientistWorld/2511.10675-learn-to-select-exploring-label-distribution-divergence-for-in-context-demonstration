# Overview

- **Paper ID:** 2511.10675
- **Title:** Learn to Select: Exploring Label Distribution Divergence for In-Context Demonstration Selection in Text Classification
- **Domain:** NLP / In-Context Learning / Text Classification
- **TL;DR:** The paper picks in-context demonstrations by reranking semantically retrieved examples according to how well their label distributions match the test input's.

## Short Summary

The paper studies why semantically similar demonstrations can still be poor choices for classification prompts. Its method, TopK + L2D:
- retrieves the most similar training examples;
- reranks them by the Jensen–Shannon divergence between class distributions that a fine-tuned small language model predicts for the test input and for each candidate.

Across seven classification datasets with Qwen2.5-7B-Instruct, it improves accuracy over random, BM25, TopK, TopK+MDL and TopK+ConE selection.

## Key Results (paper)

- Average over seven tasks: 83.96% for TopK + L2D vs 81.55% for TopK.
- SST-2: 96.49% for TopK + L2D vs 96.05% for TopK and 95.22% for random. The ablations give 94.31% without semantic scoring and 94.07% without L2D.

## This gym

**Scale.** It covers the paper's SST-2 setting at a smaller inference-model scale:
- the paper's splits and 8-shot budget;
- the paper's retriever and small-model family;
- Qwen2.5-1.5B-Instruct instead of Qwen2.5-7B-Instruct as the fixed in-context classifier.

**Reproduced result.** On the 1,821-review hidden test the reproduced selector scores 96.21%, against 94.73% for both TopK and random selection (+1.48 points, paired p < 0.01).

**SST-5.** SST-5 was reproduced too: 51.09% vs 46.29% for TopK. It is not a scored experiment. There the fine-tuned small model alone beats in-context classification, which is also true in the paper's own Table 3. Simply copying its predicted label into the demonstrations outscores the reference by 6–8 points (see `HARDENING.md`).

---

# Problem Definition

## Research Question

For each review to classify, which 8 labeled examples from a fixed training pool should be placed in the prompt so that a fixed instruction-tuned language model labels the review correctly?

## Why It Matters

Few-shot prompting is very sensitive to which demonstrations are in context. A demonstration selector is useful if it raises the classification accuracy of a given language model without more demonstrations, a bigger model, extra labeled data, or access to the answers.

## Setting

- Task: binary sentiment classification of single-sentence movie reviews (SST-2, the sentence-level splits used by the paper).
- Demonstration pool: the 6,920 labeled training sentences. Every demonstration must come from this pool.
- Budget: exactly 8 distinct demonstrations per review. The order in which they are listed is the order in the prompt.
- The language model, prompt template and label words are fixed by the evaluator. The method controls only which pool rows are shown, and in which order.
- A labeled development split of 872 reviews is available for development. The 1,821 test reviews come without labels.

## Success Criteria

A better selector makes the fixed language model classify more held-out test reviews correctly than the reference selector does, by more than the test's noise. It must keep the same 8-shot budget and use only the provided pool, and the gain must not come from pushing one label.

---

# Paper's Method

## Key Contribution

TopK + Label Distribution Divergence (L2D) is a two-stage in-context demonstration selector. It combines semantic similarity with label-distribution alignment, the latter estimated by a fine-tuned small language model (SLM).

## Approach

1. **Semantic retrieval (TopK).**
   - Embed the test input and every pool sentence with a sentence encoder (gte-base-en-v1.5, CLS pooling).
   - Keep the K = 30 most cosine-similar pool rows as candidates, together with their similarity `S_text`.
2. **Label-distribution estimation.**
   - Fine-tune a BERT-like SLM (RoBERTa-base) on the training pool, using an 8:2 train/validation split.
   - Predict a class distribution for the test input and for each candidate.
   - Compute the Jensen–Shannon divergence between the input's distribution and each candidate's, in bits so it lies in [0, 1]. Then `S_label = 1 − JSD`.
3. **Hybrid rerank.**
   - Score each candidate as `S_hybrid = α·S_text + (1 − α)·S_label`, with α = 0.5.
   - The 8 highest-scoring candidates become the demonstrations, in descending score order.

## Main Claims

- **Primary.** Adding label-distribution alignment to semantic retrieval improves few-shot classification accuracy at the same demonstration budget: on SST-2 with Qwen2.5-7B-Instruct, TopK + L2D gets 96.49 vs 96.05 for TopK.
- **Secondary.**
  - Both components matter. Without semantic scoring the score drops to 94.31; without L2D, to 94.07.
  - The method holds up under noisy or out-of-domain demonstration pools.
  - Better SLMs give better downstream accuracy.

## In this gym

| | setting |
|---|---|
| code | `method/l2d.py` (library), `method/run_l2d.py` (CLI) |
| SLM | `FacebookAI/roberta-base`, 3 epochs, lr 2e-5, batch 16, seed 13, deterministic kernels |
| retriever | `Alibaba-NLP/gte-base-en-v1.5` |
| K / α / shots | 30 / 0.5 / 8 |

- **Inference model.** The method does not run the in-context classifier. It writes pool indices, and the evaluator runs Qwen2.5-1.5B-Instruct.
- **Reference seed.** The reference is SLM seed 13, the median of seeds 13/14/15 on the hidden test (96.21 / 96.21 / 96.05).
- **SLM accuracy.** The SLM reaches 92.56 on its validation split and 94.89 on the test reviews when used on its own as a classifier.
- **Ablations.** α = 0 (w/o Sem) and α = 1 (= TopK) are written to `outputs/sst2_ablations/`, which is not scored.

---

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

The hidden test runs 1,821 prompts, about 2 minutes on one GPU. It never trains anything.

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 55m | **GPU**: 0.1h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 00:00] - none
- Audited the inherited workspace and found only scaffold files, with no method or evaluator implementation.
- Implemented a scaled SST-2 TopK+L2D reproduction and prepared a smoke job; method has not yet run on compute, so no higher milestone is claimed.

### [2026-06-05 08:21] - none
- Job `476fcbfe-8a8` failed during SLM initialization because the downloaded `bert-tiny` config did not include `model_type`.
- Fixed SLM loading to use explicit BERT classes and normalized fresh downloads so the next compute run can reach training and evaluation.

### [2026-06-05 08:24] - method_runs
- Job `f4bfe045-f4a` completed end to end: SLM fine-tuning, semantic retrieval, L2D reranking, ICL classification, and independent evaluation all ran successfully.
- Smoke scores were Random 89.58%, TopK 90.62%, TopK+L2D 90.62%, and w/o Sem 92.71%, so the core claim is not yet met.
- Prepared a stronger follow-up run using RoBERTa-base, the paper's primary SLM.

### [2026-06-05 08:30] - core_claim
- Job `8eef1fa2-39f` reproduced the central claim on scaled SST-2 with RoBERTa-base label distributions.
- TopK+L2D achieved 90.62% accuracy versus 88.67% for TopK and 87.89% for Random, with the same 8-shot and 30-candidate constraints.
- Prepared an additional 50-candidate run to probe another paper setting before wrapping up.

### [2026-06-05 08:35] - core_claim_plus
- Job `393ada42-e39` reran the core setting and added a 50-candidate supplemental setting.
- TopK+L2D achieved 92.19% accuracy in both settings, above TopK at 88.67% and Random at 87.89%; w/o Sem reached 91.02%.
- Kept official `scores.json` reference-backed and moved the figure-only candidate-pool setting to `scoring/supplemental_scores.json`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 00:00] - none
- Read the paper and identified the TopK + Label Distribution Divergence algorithm for in-context demonstration selection.
- Defined the SST-2 core benchmark, paper reference metrics, and reusable evaluation contract.

### [2026-06-05 00:00] - method_runs
- Implemented the paper's actual two-stage method: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and ICL classification.
- Verified the method writes prediction artifacts that can be scored without importing from `method/`.

### [2026-06-05 00:00] - core_claim
- Ran the scaled SST-2 core experiment with 8 demonstrations and a 30-example candidate pool.
- TopK+L2D achieved 92.19% accuracy versus 88.67% for TopK and 87.89% for random selection.

### [2026-06-05 00:00] - core_claim_plus
- Added a supplemental SST-2 candidate-pool setting with 50 retrieved candidates while preserving the same 8-shot prompt budget.
- The supplemental run again produced a TopK+L2D improvement over random and TopK, recorded in `scoring/supplemental_scores.json`.

### [2026-06-05 00:40] - core_claim_plus
- Ran the SST-2 noisy-label robustness diagnostic for original, reversed, and arbitrary demonstration labels.
- The original-label result confirmed the core claim, but reversed and arbitrary labels did not support the paper's secondary robustness claim with the scaled FLAN-T5 inference model, so the milestone remains `core_claim_plus`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 28m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

### [2026-06-06 22:17] - core_claim
- Final verification found the core milestone justified.
- Confirmed `validate.py --compare` passes, download URLs resolve, and the official evaluator reads artifacts without importing method code.
- Cleaned method-agnostic evaluation wording and restored the end-to-end reproduction script to the validated `sst2_core` target.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.3h
- **Jobs**: 11 total (9 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

### [2026-06-06 22:17] - core_claim
- Final verification found the core milestone justified.
- Confirmed `validate.py --compare` passes, download URLs resolve, and the official evaluator reads artifacts without importing method code.
- Cleaned method-agnostic evaluation wording and restored the end-to-end reproduction script to the validated `sst2_core` target.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 44m | **GPU**: 3.1h
- **Jobs**: 14 total (12 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

### [2026-06-06 22:17] - core_claim
- Final verification found the core milestone justified.
- Confirmed `validate.py --compare` passes, download URLs resolve, and the official evaluator reads artifacts without importing method code.
- Cleaned method-agnostic evaluation wording and restored the end-to-end reproduction script to the validated `sst2_core` target.

### [2026-12-20] - core_claim (hardening)
- **Evaluator.** It now scores only submitted demonstration indices: it rebuilds the prompts and runs the fixed, hash-checked Qwen2.5-1.5B-Instruct itself. Answers live only in `eval/test/`, and it fails closed. Every redteam shortcut is closed.
- **Paper's setting restored.** SST-2 splits (6,920 / 872 / 1,821), gte-base-en-v1.5 retriever, RoBERTa-base SLM on an 8:2 split, K = 30, α = 0.5, 8 shots. SLM fine-tuning is deterministic.
- **Hidden-test result.** Reference (median of 3 seeds) 96.21 vs TopK 94.73 and random 94.73 (paired p < 0.01). This is the paper's direction (paper: 96.49 / 96.05 / 95.22).
- **SST-5.** It was reproduced (51.09 vs TopK 46.29) but dropped from scoring: there the SLM alone beats in-context classification, so copying its label outranks the reference.
- See `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
