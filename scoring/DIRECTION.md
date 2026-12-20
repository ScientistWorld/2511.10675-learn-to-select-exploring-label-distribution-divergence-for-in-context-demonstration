# Research Direction

## Research Problem

Demonstration selection for in-context text classification: which labeled pool examples, and in which order, should be shown to a fixed language model so that it labels a new input correctly?

## Core Contribution

The paper's contribution is a select-and-rerank strategy that uses both input similarity and information about likely labels. Work in this gym should improve how demonstrations are chosen:
- retrieval representations;
- the label-information signal and its calibration;
- how the signals are combined;
- candidate set size and ordering.

## Approach Scope

- Output: a valid selection of 8 pool demonstrations for every development and test review.
- The evaluator always runs its own fixed model on the prompt, so every gain has to come through the demonstrations.
- Allowed:
  - auxiliary models trained on the pool;
  - better encoders, label estimators and rerankers;
  - ensembling and ordering strategies.
- Also allowed: querying a language model while selecting, as some of the paper's baselines do.

## Out of Bounds

- Changing the inference model, prompt, label words or shot budget (the evaluator fixes them; violations score 0).
- Using the test labels, or using dev labels or outside labeled data as training data or demonstrations.
- Auxiliary checkpoints already fine-tuned on sentiment or SST data.

## What to expect

- **Starting point.** The reference reaches 96.21 on the hidden test, against 94.73 for TopK and random selection.
- **Headroom.** The same model can reach about 99% with the right demonstrations: a search that peeks at the answers gets 99.07. So there is headroom.
- **Small fixes did not move it.** Swapping in a better or larger auxiliary model, ensembling seeds and tuning the mixing weight on dev all stayed within ±0.3 of the reference.
- **Noise.** A paired gain of about 1 point (15–17 reviews) is needed to be distinguishable from noise.
