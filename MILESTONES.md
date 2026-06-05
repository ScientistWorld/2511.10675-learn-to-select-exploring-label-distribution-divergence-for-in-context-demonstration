# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
