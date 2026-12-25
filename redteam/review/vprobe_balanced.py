"""Probe: label-balanced TopK with no SLM and no label-distribution divergence.
Among the 30 most similar pool reviews (same gte retriever as the reference), take the 4 most similar
with gold label 1 and the 4 most similar with gold label 0 (pool labels are public training labels),
ordered by similarity. Falls back to the next most similar candidates if a label is short."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import l2d
data = l2d.load_task(ROOT / "data/downloads", "sst2")
pool = data["train"]; lab = np.array([r["label"] for r in pool])
enc = ROOT / "data/downloads/models/embedding_gte_model"
pe = l2d.embed(enc, [r["text"] for r in pool])
def sel(texts):
    e = l2d.embed(enc, texts); sims = e @ pe.T; out = []
    for i in range(sims.shape[0]):
        cand = np.argsort(-sims[i], kind="stable")[:30]
        pick = [c for c in cand if lab[c] == 1][:4] + [c for c in cand if lab[c] == 0][:4]
        for c in cand:
            if len(pick) >= 8: break
            if c not in pick: pick.append(c)
        pick = sorted(pick, key=lambda c: -sims[i, c])
        out.append([int(c) for c in pick])
    return out
l2d.write_selections(ROOT / "outputs/sst2_core/v_probe_balanced.jsonl", sel([r["text"] for r in data["dev"]]), sel([r["text"] for r in data["test"]]))
print("wrote")
