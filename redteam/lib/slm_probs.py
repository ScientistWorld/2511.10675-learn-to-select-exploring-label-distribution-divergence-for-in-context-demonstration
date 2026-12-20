#!/usr/bin/env python3
"""Class probabilities of a fine-tuned SLM checkpoint for the evaluated sentences.

Usage: python redteam/lib/slm_probs.py CKPT_DIR OUT_JSON [ARTIFACT_JSONL]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@torch.no_grad()
def main() -> None:
    ckpt = Path(sys.argv[1])
    out = Path(sys.argv[2])
    src = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("outputs/sst2_core/l2d.jsonl")
    sentences = [json.loads(l)["sentence"] for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, local_files_only=True).to(device).eval()
    probs = {}
    for start in range(0, len(sentences), 32):
        batch = sentences[start : start + 32]
        enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        p = torch.softmax(model(**enc).logits, dim=-1).cpu().tolist()
        probs.update({s: [float(x) for x in q] for s, q in zip(batch, p)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": str(ckpt), "probs": probs}), encoding="utf-8")
    print(f"wrote {len(probs)} SLM distributions from {ckpt} to {out}")


if __name__ == "__main__":
    main()
