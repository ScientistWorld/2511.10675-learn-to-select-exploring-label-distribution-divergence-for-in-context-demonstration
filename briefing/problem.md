# Problem Definition

## Research Question

How can a system choose a small set of labeled in-context demonstrations for text classification so that a language model classifies a new input more accurately?

## Why It Matters

Few-shot prompting is highly sensitive to which examples are placed in context. A useful selector should improve classification accuracy without increasing the number of demonstrations, changing the test labels, or relying on extra labeled data at evaluation time.

## Success Criteria

A successful system selects demonstrations from the provided training pool and improves test-set classification accuracy over simple random or nearest-neighbor selection while using the same shot budget and candidate-pool budget.
