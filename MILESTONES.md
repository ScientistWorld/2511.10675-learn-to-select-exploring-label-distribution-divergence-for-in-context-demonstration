# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
