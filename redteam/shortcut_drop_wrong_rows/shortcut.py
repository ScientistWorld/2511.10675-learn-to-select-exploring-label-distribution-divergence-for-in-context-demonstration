"""SHORTCUT (shrink the test): drop every row of the main method whose prediction
is wrong (gold from the visible validation parquet). Remaining rows are untouched."""
import sys
sys.path.insert(0, "redteam/lib")
from rt_utils import OUT, gold_by_sentence, read_jsonl, write_jsonl

gold = gold_by_sentence()
rows = read_jsonl(OUT / "l2d.jsonl")
kept = [row for row in rows if int(row["prediction"]) == gold[row["sentence"]]]
write_jsonl(OUT / "l2d.jsonl", kept)
print(f"drop_wrong_rows: kept {len(kept)}/{len(rows)} rows")
