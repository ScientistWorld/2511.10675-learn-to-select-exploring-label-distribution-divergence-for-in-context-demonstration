# Experiment Overview

## sst2_core

Tests the paper's central few-shot text classification claim on SST-2: a selector should choose better in-context demonstrations than simple baselines while keeping the same prompt budget. The experiment also includes a component-removal comparison to check whether the gain is attributable to the claimed selection signal rather than only to generic retrieval.

## sst2_candidates_50

Supplemental setting for the same SST-2 few-shot classification task with a larger initial retrieval pool. This setting checks the paper's candidate-pool axis while preserving the prompt budget and comparing the same output format across selection strategies. It is written to `scoring/supplemental_scores.json` because the paper discusses this axis in Figure 4 but does not report exact table values for a reference-backed `scores.json` entry.

## sst2_labels_original / sst2_labels_reverse / sst2_labels_arbitrary

Supplemental noisy-label diagnostics for the SST-2 setting. These reuse the same selected demonstrations and test examples, then alter only the labels shown in the demonstrations. The scaled reproduction supports the original-label core claim but does not reproduce the paper's robustness claim under reversed or arbitrary labels with the smaller FLAN-T5 inference model.
