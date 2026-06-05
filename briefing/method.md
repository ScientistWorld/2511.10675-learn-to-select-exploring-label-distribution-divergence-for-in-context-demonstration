# Paper's Method

## Key Contribution

The paper proposes TopK + Label Distribution Divergence (L2D), a two-stage in-context demonstration selector that combines semantic similarity with label-distribution alignment.

## Approach

For each test example, the method first embeds the test input and training inputs and retrieves the top candidate demonstrations by cosine similarity. It separately fine-tunes a BERT-like small language model on the task training set, then uses that model to predict class probability distributions for the test example and each candidate. The method computes Jensen-Shannon divergence between each candidate distribution and the test distribution, converts it into a label-alignment score, and combines it with semantic similarity using a weighted hybrid score. The highest-scoring examples are used as the final in-context demonstrations.

## Main Claims

The primary claim is that adding label-distribution alignment to semantic retrieval improves few-shot text classification accuracy under the same demonstration budget. Secondary claims are that both semantic similarity and distribution alignment are necessary, the method is robust under noisy or shifted demonstration pools, and better small-model label-distribution estimates correlate with better downstream in-context performance.
