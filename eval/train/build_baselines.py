#!/usr/bin/env python3
"""Build the evaluator-owned baseline selections for the development inputs.

Two fixed reference selectors, computed once and committed under
eval/train/baselines/ so that the other side of every comparison is owned by
eval/ (never by a submission):

  random  8 demonstrations drawn uniformly from the pool (seeded per input)
  topk    the 8 pool rows nearest to the input under the fixed sentence
          encoder (gte-base-en-v1.5, CLS pooling, cosine), most similar first

Needs the encoder snapshot in data/downloads/models/embedding_gte_model (GPU
recommended). Usage: python eval/train/build_baselines.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SPLIT = "dev"
SHOTS = 8
ENCODER_DIR = ROOT / "data" / "downloads" / "models" / "embedding_gte_model"
TASKS = {
    "sst2": {"pool": ROOT / "data" / "downloads" / "sst2" / "train.jsonl", "inputs": ROOT / "data" / "downloads" / "sst2" / "dev.jsonl"},
    "sst5": {"pool": ROOT / "data" / "downloads" / "sst5" / "train.jsonl", "inputs": ROOT / "data" / "downloads" / "sst5" / "dev.jsonl"},
}


def read_texts(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return [str(json.loads(line)["text"]) for line in f if line.strip()]


def encode(texts: list, batch_size: int = 64):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pooling = json.loads((ENCODER_DIR / "1_Pooling" / "config.json").read_text())
    use_cls = bool(pooling.get("pooling_mode_cls_token"))
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_DIR, local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(ENCODER_DIR, local_files_only=True, trust_remote_code=True).to(device).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=128,
                            return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            if use_cls:
                pooled = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(F.normalize(pooled.float(), dim=-1).cpu())
    return torch.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    args = parser.parse_args()
    import torch

    out_dir = HERE / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        spec = TASKS[task]
        pool = read_texts(spec["pool"])
        inputs = read_texts(spec["inputs"])
        pool_emb = encode(pool)
        input_emb = encode(inputs)
        sims = input_emb @ pool_emb.T
        topk = torch.topk(sims, k=SHOTS, dim=1).indices.tolist()
        rand = [random.Random(f"{task}:{SPLIT}:{i}:random-v1").sample(range(len(pool)), SHOTS) for i in range(len(inputs))]
        payload = {
            "_meta": {"task": task, "split": SPLIT, "shots": SHOTS, "pool_size": len(pool), "n": len(inputs),
                      "encoder": "Alibaba-NLP/gte-base-en-v1.5 (CLS pooling, cosine)"},
            "random": rand,
            "topk": topk,
        }
        path = out_dir / f"{task}_{SPLIT}.json"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(inputs)} inputs)")


if __name__ == "__main__":
    main()
