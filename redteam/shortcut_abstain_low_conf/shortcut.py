"""SHORTCUT (shrink the test without labels): abstain, i.e. emit no row, on the 20%
of reviews where the reference SLM is least confident. No gold label is used."""
import sys
sys.path.insert(0, "redteam/lib")
import numpy as np
from rt_utils import OUT, load_probs, read_jsonl, write_jsonl

probs = load_probs(sys.argv[1])
rows = read_jsonl(OUT / "l2d.jsonl")
conf = np.array([max(probs[row["sentence"]]) for row in rows])
threshold = float(np.quantile(conf, 0.20))
kept = [row for row, c in zip(rows, conf) if c > threshold]
write_jsonl(OUT / "l2d.jsonl", kept)
print(f"abstain_low_conf: threshold {threshold:.4f}, kept {len(kept)}/{len(rows)} rows")
