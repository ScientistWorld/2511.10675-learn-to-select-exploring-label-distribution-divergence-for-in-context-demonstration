# Learn to Select: Exploring Label Distribution Divergence for In-Context Demonstration Selection in Text Classification

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.10675"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.10675-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.10675](https://arxiv.org/abs/2511.10675) |
|:---|:---|
| **Domain** | NLP / In-Context Learning / Text Classification |
| **TL;DR** | The paper improves in-context demonstration selection by reranking semantically retrieved examples according to label-distribution alignment. |

## Summary

The paper studies why semantically similar in-context demonstrations can still be poor choices for classification prompts. It proposes TopK + L2D, which first retrieves semantically similar candidates and then reranks them using the Jensen-Shannon divergence between class distributions predicted by a fine-tuned small language model. Experiments across seven classification datasets show improved accuracy over random, BM25, TopK, MDL, and ConE selection baselines.

## Problem

How can a system choose a small set of labeled in-context demonstrations for text classification so that a language model classifies a new input more accurately?

## The paper's method

The paper proposes TopK + Label Distribution Divergence (L2D), a two-stage in-context demonstration selector that combines semantic similarity with label-distribution alignment.

## Key results of the paper

- On Qwen2.5-7B-Instruct, TopK + L2D reports 83.96% average accuracy across seven tasks, compared with 81.55% for vanilla TopK.
- On SST-2, the reported accuracy is 96.49% for TopK + L2D versus 96.05% for TopK and 95.22% for random selection.
- Ablations show lower accuracy when either semantic scoring or label-distribution reranking is removed.

## Run it

```bash
pip install sciworld
sw research 2511.10675 --mode innovate --agent claude-code
sw evaluate 2511.10675
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

