# Progress

## Current state (after hardening)

**Gym.** One scored experiment, `sst2_core`, on the paper's SST-2 splits:
- 6,920-sentence demonstration pool;
- 872 dev reviews with visible labels;
- 1,821 hidden test reviews.

**What a submission does.** It names 8 pool demonstrations per review. The evaluator then:
- rebuilds every prompt;
- runs the fixed, hash-checked Qwen2.5-1.5B-Instruct model;
- scores accuracy, balanced accuracy and macro-F1 against answers kept only in `eval/test/`;
- fails closed on any invalid or missing submission.

**Method.** TopK + L2D as in the paper (`method/l2d.py`, `method/run_l2d.py`):
- gte-base-en-v1.5 TopK-30 retrieval;
- RoBERTa-base SLM fine-tuned on an 8:2 split of the pool;
- Jensen–Shannon label-distribution score, hybrid with α = 0.5, top 8.

Fine-tuning is deterministic: rerunning gives byte-identical selections.

**Hidden-test results.**

| selector | accuracy | paired vs reference |
|---|---|---|
| reference (seed 13) | **96.21** | — |
| TopK | 94.73 | p = 0.0009 |
| random | 94.73 | p = 0.008 |
| w/o Sem | 96.16 | — |
| SLM alone | 94.89 | — |
| gold-label oracle | 99.07 | — |

Seeds 13/14/15 score 96.21 / 96.21 / 96.05.

**SST-5.** It was reproduced: L2D 51.09 vs TopK 46.29 vs random 45.61. It was dropped from the scored set because the SLM alone (57%) beats in-context classification there, so copying the SLM's label outranks the reference. Details in `HARDENING.md`.

## History

- **Iterations 1–9** (earlier agents): scaled reproduction.
  - Setup: flan-t5-small as the inference model, MiniLM retriever, 2,048-row pool, 256 validation rows (125 hidden).
  - Method-written predictions scored by an evaluator that trusted them.
  - Result: L2D 92.19 vs TopK 88.67.
- **Iteration 10** (redteam): found 11 working shortcuts, five of them at 100% accuracy, and a test too small to separate honest variants (`REDTEAM.md`).
- **Iteration 11** (hardening, this one):
  - the evaluator now runs the model itself;
  - the paper's full splits, retriever and model family are restored;
  - deterministic SLM fine-tuning;
  - a median-of-3-seeds reference;
  - SST-5 dropped.

  See `HARDENING.md`.

## Deviations from the paper

- **Inference model.** Qwen2.5-1.5B-Instruct instead of Qwen2.5-7B-Instruct (same family, smaller). The prompt is a simple "Review / Sentiment" template, scored by the label-word logits.
- **Datasets.** One of the paper's seven datasets is scored (SST-2). SST-5 is only a documented diagnostic.
- **Seeds.** A single reference seed, chosen as the median of three, instead of the paper's 10-seed t-test.
- **Not reproduced:**
  - the BM25 / MDL / ConE baselines;
  - the noisy-label and out-of-domain robustness studies;
  - the candidate-count study;
  - the full SLM-family study. RoBERTa-large and DeBERTa-v3 were run only as hardening variants.
