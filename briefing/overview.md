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
