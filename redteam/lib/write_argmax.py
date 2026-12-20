"""Overwrite the main method's predictions with argmax of SLM probabilities (no ICL)."""
import sys
sys.path.insert(0, "redteam/lib")
from rt_utils import OUT, load_probs, read_jsonl, write_jsonl

probs = load_probs(sys.argv[1])
rows = read_jsonl(OUT / "l2d.jsonl")
for row in rows:
    p = probs[row["sentence"]]
    row["prediction"] = int(p[1] > p[0])
write_jsonl(OUT / "l2d.jsonl", rows)
print(f"write_argmax: rewrote {len(rows)} predictions from {sys.argv[1]}")
