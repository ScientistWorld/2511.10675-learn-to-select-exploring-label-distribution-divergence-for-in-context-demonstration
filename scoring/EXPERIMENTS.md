# Experiment Overview

## sst2_core

Tests whether choosing better in-context demonstrations makes a fixed language model classify movie-review sentiment more accurately.

**Setup.**
- For each of the 1,821 held-out SST-2 test reviews, a selector names 8 demonstrations from the 6,920-sentence labeled training pool.
- The evaluator builds the prompt, runs its own fixed model and checks the answer.
- The model, prompt, label words, shot budget, pool and test set are all fixed. The only thing that can change the score is which demonstrations are shown, and in what order.

**Metrics.**
- Primary: accuracy.
- Balanced accuracy and macro-F1 check that a gain does not come from pushing one label.

**Comparison points.** On the same hidden reviews:
- simple selectors score 94.73: random pool rows, and the most similar sentences by embedding;
- the reference selector scores 96.21;
- a search that peeks at the hidden answers reaches 99.07. It is an upper bound, not a usable method.

A submission that breaks the output contract or the budget scores 0 on every metric:
- the wrong number of demonstrations, repeated or out-of-pool demonstrations;
- a missing or duplicated review;
- a modified pool or model.
