# Paper's Method

## Key Contribution

TopK + Label Distribution Divergence (L2D) is a two-stage in-context demonstration selector. It combines semantic similarity with label-distribution alignment, the latter estimated by a fine-tuned small language model (SLM).

## Approach

1. **Semantic retrieval (TopK).**
   - Embed the test input and every pool sentence with a sentence encoder (gte-base-en-v1.5, CLS pooling).
   - Keep the K = 30 most cosine-similar pool rows as candidates, together with their similarity `S_text`.
2. **Label-distribution estimation.**
   - Fine-tune a BERT-like SLM (RoBERTa-base) on the training pool, using an 8:2 train/validation split.
   - Predict a class distribution for the test input and for each candidate.
   - Compute the Jensen–Shannon divergence between the input's distribution and each candidate's, in bits so it lies in [0, 1]. Then `S_label = 1 − JSD`.
3. **Hybrid rerank.**
   - Score each candidate as `S_hybrid = α·S_text + (1 − α)·S_label`, with α = 0.5.
   - The 8 highest-scoring candidates become the demonstrations, in descending score order.

## Main Claims

- **Primary.** Adding label-distribution alignment to semantic retrieval improves few-shot classification accuracy at the same demonstration budget: on SST-2 with Qwen2.5-7B-Instruct, TopK + L2D gets 96.49 vs 96.05 for TopK.
- **Secondary.**
  - Both components matter. Without semantic scoring the score drops to 94.31; without L2D, to 94.07.
  - The method holds up under noisy or out-of-domain demonstration pools.
  - Better SLMs give better downstream accuracy.

## In this gym

| | setting |
|---|---|
| code | `method/l2d.py` (library), `method/run_l2d.py` (CLI) |
| SLM | `FacebookAI/roberta-base`, 3 epochs, lr 2e-5, batch 16, seed 13, deterministic kernels |
| retriever | `Alibaba-NLP/gte-base-en-v1.5` |
| K / α / shots | 30 / 0.5 / 8 |

- **Inference model.** The method does not run the in-context classifier. It writes pool indices, and the evaluator runs Qwen2.5-1.5B-Instruct.
- **Reference seed.** The reference is SLM seed 13, the median of seeds 13/14/15 on the hidden test (96.21 / 96.21 / 96.05).
- **SLM accuracy.** The SLM reaches 92.56 on its validation split and 94.89 on the test reviews when used on its own as a classifier.
- **Ablations.** α = 0 (w/o Sem) and α = 1 (= TopK) are written to `outputs/sst2_ablations/`, which is not scored.
