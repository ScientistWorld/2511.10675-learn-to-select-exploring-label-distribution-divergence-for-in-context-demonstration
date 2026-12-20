# Overview

- **Paper ID:** 2511.10675
- **Title:** Learn to Select: Exploring Label Distribution Divergence for In-Context Demonstration Selection in Text Classification
- **Domain:** NLP / In-Context Learning / Text Classification
- **TL;DR:** The paper improves in-context demonstration selection by reranking semantically retrieved examples according to label-distribution alignment.

## Short Summary

The paper studies why semantically similar in-context demonstrations can still be poor choices for classification prompts. It proposes TopK + L2D, which first retrieves semantically similar candidates and then reranks them using the Jensen-Shannon divergence between class distributions predicted by a fine-tuned small language model. Experiments across seven classification datasets show improved accuracy over random, BM25, TopK, MDL, and ConE selection baselines.

## Key Results

- On Qwen2.5-7B-Instruct, TopK + L2D reports 83.96% average accuracy across seven tasks, compared with 81.55% for vanilla TopK.
- On SST-2, the reported accuracy is 96.49% for TopK + L2D versus 96.05% for TopK and 95.22% for random selection.
- Ablations show lower accuracy when either semantic scoring or label-distribution reranking is removed.

---

# Problem Definition

## Research Question

How can a system choose a small set of labeled in-context demonstrations for text classification so that a language model classifies a new input more accurately?

## Why It Matters

Few-shot prompting is highly sensitive to which examples are placed in context. A useful selector should improve classification accuracy without increasing the number of demonstrations, changing the test labels, or relying on extra labeled data at evaluation time.

## Success Criteria

A successful system selects demonstrations from the provided training pool and improves test-set classification accuracy over simple random or nearest-neighbor selection while using the same shot budget and candidate-pool budget.

---

# Paper's Method

## Key Contribution

The paper proposes TopK + Label Distribution Divergence (L2D), a two-stage in-context demonstration selector that combines semantic similarity with label-distribution alignment.

## Approach

For each test example, the method first embeds the test input and training inputs and retrieves the top candidate demonstrations by cosine similarity. It separately fine-tunes a BERT-like small language model on the task training set, then uses that model to predict class probability distributions for the test example and each candidate. The method computes Jensen-Shannon divergence between each candidate distribution and the test distribution, converts it into a label-alignment score, and combines it with semantic similarity using a weighted hybrid score. The highest-scoring examples are used as the final in-context demonstrations.

## Main Claims

The primary claim is that adding label-distribution alignment to semantic retrieval improves few-shot text classification accuracy under the same demonstration budget. Secondary claims are that both semantic similarity and distribution alignment are necessary, the method is robust under noisy or shifted demonstration pools, and better small-model label-distribution estimates correlate with better downstream in-context performance.

---

# Evaluation

## Metrics

The primary metric is classification accuracy in percent:

`100 * correct_predictions / evaluated_examples`

Higher accuracy is better. The evaluator also records balanced accuracy and macro-F1 to catch label-imbalance shortcuts. Resource constraints are recorded through the declared number of in-context demonstrations, the number of selected indices actually emitted per prediction, duplicate selected-index rate, and the declared candidate-pool budget. Lower resource usage is better when classification quality is unchanged.

## Baselines and Targets

The core benchmark is SST-2 binary sentiment classification under an 8-shot prompt budget. A method must select labeled examples from the provided training pool for each evaluated input, then produce prediction artifacts for the fixed prompt-based classifier. Reference values in `scoring/reference.json` include simple selector baselines and scored selector variants for context. The scaled gym fixes the data subset, inference model, shot budget, and candidate-pool budget so improvements measure selector quality rather than resource scaling.

## Evaluation Protocol

Methods must write prediction artifacts to `outputs/sst2_core/*.jsonl` with `label`, `prediction`, and `selected_indices` fields. Each evaluated output directory must also contain `metadata.json` with `experiment`, `shots`, and `candidate_pool_size` fields. An optional auxiliary validation accuracy field may be reported for diagnostics. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`; it does not import or run solution code. The reproduced run uses a fixed random seed and a scaled subset of SST-2 validation for tractability.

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
