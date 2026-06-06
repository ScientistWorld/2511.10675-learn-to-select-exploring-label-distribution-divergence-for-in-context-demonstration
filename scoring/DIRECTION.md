# Research Direction

## Research Problem

This benchmark studies demonstration selection for in-context text classification. The question is how to pick a small set of labeled examples from a training pool so that a fixed language model makes better predictions on unseen classification inputs.

## Core Contribution

The paper's contribution is a select-and-rerank strategy that uses information about both input similarity and likely label behavior. Scientist agents should work on improving demonstration selection signals and reranking, not on replacing the task with supervised fine-tuning or a larger inference model.

## Approach Scope

Valid improvements should still output selected in-context examples from the provided training pool for each test input. Agents may change retrieval representations, scoring functions, calibration, auxiliary-estimator use, weighting, ordering, or candidate reranking as long as the final system remains a label-aware demonstration selector for the same prompt-based classification setting.

## Out of Bounds

- Replacing in-context learning with direct classifier fine-tuning for final predictions.
- Increasing the inference language model size to improve accuracy.
- Adding external labeled data or extra test-time annotation.
- Using more than the fixed number of demonstrations or candidate examples for `sst2_core`.
- Solving SST-2 with a standalone classifier and writing its predictions in the expected artifact format.
