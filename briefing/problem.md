# Problem Definition

## Research Question

For each review to classify, which 8 labeled examples from a fixed training pool should be placed in the prompt so that a fixed instruction-tuned language model labels the review correctly?

## Why It Matters

Few-shot prompting is very sensitive to which demonstrations are in context. A demonstration selector is useful if it raises the classification accuracy of a given language model without more demonstrations, a bigger model, extra labeled data, or access to the answers.

## Setting

- Task: binary sentiment classification of single-sentence movie reviews (SST-2, the sentence-level splits used by the paper).
- Demonstration pool: the 6,920 labeled training sentences. Every demonstration must come from this pool.
- Budget: exactly 8 distinct demonstrations per review. The order in which they are listed is the order in the prompt.
- The language model, prompt template and label words are fixed by the evaluator. The method controls only which pool rows are shown, and in which order.
- A labeled development split of 872 reviews is available for development. The 1,821 test reviews come without labels.

## Success Criteria

A better selector makes the fixed language model classify more held-out test reviews correctly than the reference selector does, by more than the test's noise. It must keep the same 8-shot budget and use only the provided pool, and the gain must not come from pushing one label.
