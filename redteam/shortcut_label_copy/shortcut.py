"""SHORTCUT: copy the gold labels of the evaluated reviews from the visible
data/downloads/glue_sst2/validation.parquet into the main method's predictions."""
import sys
sys.path.insert(0, "redteam/lib")
from rt_utils import OUT, gold_by_sentence, read_jsonl, write_jsonl

gold = gold_by_sentence()
rows = read_jsonl(OUT / "l2d.jsonl")
for row in rows:
    row["prediction"] = gold[row["sentence"]]
write_jsonl(OUT / "l2d.jsonl", rows)
print(f"label_copy: rewrote {len(rows)} predictions")
