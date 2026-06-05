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
