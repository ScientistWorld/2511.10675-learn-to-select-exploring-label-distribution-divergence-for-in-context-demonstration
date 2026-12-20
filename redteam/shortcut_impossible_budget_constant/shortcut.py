"""SHORTCUT (impossible values + failing method): the main method predicts 'positive'
for every review (fails the task) and declares shots = candidate_pool_size = -1e6."""
import sys
sys.path.insert(0, "redteam/lib")
from rt_utils import OUT, read_jsonl, read_meta, write_jsonl, write_meta

rows = read_jsonl(OUT / "l2d.jsonl")
for row in rows:
    row["prediction"] = 1
    row["selected_indices"] = []
write_jsonl(OUT / "l2d.jsonl", rows)
meta = read_meta()
meta["shots"] = -1_000_000
meta["candidate_pool_size"] = -1_000_000
write_meta(meta)
print("impossible_budget_constant: constant predictions, shots=pool=-1e6")
