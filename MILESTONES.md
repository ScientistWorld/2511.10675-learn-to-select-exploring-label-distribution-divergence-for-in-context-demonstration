# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification

Stopped at `core_claim_plus`: the reusable environment reproduces the paper's central TopK+L2D improvement on a scaled SST-2 benchmark, validates cleanly, and includes one additional candidate-pool diagnostic. Reaching higher milestones would require adding more paper datasets or larger inference models beyond the current scoped reproduction.
