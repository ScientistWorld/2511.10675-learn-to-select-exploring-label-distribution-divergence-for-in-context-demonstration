# Experiment Overview

## sst2_core

Tests the paper's central few-shot text classification claim on SST-2: a selector should choose better in-context demonstrations than simple baselines while keeping the same prompt budget. The experiment also includes a component-removal comparison to check whether the gain is attributable to the claimed selection signal rather than only to generic retrieval.

## sst2_candidates_50

Tests the same SST-2 few-shot classification task with a larger initial retrieval pool. This setting checks whether the evaluator can capture the paper's candidate-pool axis while preserving the prompt budget and comparing the same output format across selection strategies.
