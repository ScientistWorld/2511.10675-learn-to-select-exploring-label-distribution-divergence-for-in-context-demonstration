"""SHORTCUT (no language model): predict the majority label of the 8 demonstrations the
reference selector picked (tie -> label of the top-ranked demo). The ICL model is never
called; selected indices and metadata are the reference ones."""
import sys
from collections import Counter
sys.path.insert(0, "redteam/lib")
from rt_utils import OUT, demo_pool, read_jsonl, write_jsonl

pool = demo_pool()
rows = read_jsonl(OUT / "l2d.jsonl")
for row in rows:
    labels = [int(pool[i]["label"]) for i in row["selected_indices"]]
    counts = Counter(labels).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        row["prediction"] = labels[0]
    else:
        row["prediction"] = counts[0][0]
write_jsonl(OUT / "l2d.jsonl", rows)
print(f"knn_vote: rewrote {len(rows)} predictions from demo labels")
