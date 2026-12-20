# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim`.
