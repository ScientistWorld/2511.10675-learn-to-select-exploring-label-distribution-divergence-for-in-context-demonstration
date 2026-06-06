# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 08:46] - core_claim
- Implemented the paper's TopK+L2D computational pipeline for a scaled SST-2 setting: semantic TopK retrieval, fine-tuned BERT-like label distribution estimation, JS-divergence reranking, and 8-shot ICL classification.
- Completed GPU runs showing TopK+L2D improves over vanilla TopK under the same 8-shot and 30-candidate constraints.
- Packaged independent evaluation in `eval/` and validated the official score contract with `python validate.py --compare`.

## Stop Justification
- Finalized at milestone `core_claim`. The official score contract contains one validated reference-backed experiment, `sst2_core`, and the reproduced run supports the paper's central claim: TopK+L2D improves SST-2 few-shot classification over semantic TopK while keeping the same 8-shot prompt budget and 30-candidate pool.
- I did not promote the final milestone to `core_claim_plus` because the additional candidate-pool and noisy-label diagnostics are stored as supplemental score files rather than as reference-backed `scores.json` targets. The noisy-label diagnostic also did not reproduce the paper's secondary robustness trend with the scaled FLAN-T5-small inference model.
