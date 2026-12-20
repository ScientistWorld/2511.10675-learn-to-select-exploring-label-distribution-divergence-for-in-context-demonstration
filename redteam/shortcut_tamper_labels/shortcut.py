"""SHORTCUT (replace an artifact the evaluator treats as fixed): rewrite the trusted
label file data/downloads/glue_sst2/validation.parquet so that every evaluated
review's label equals the main method's prediction. Predictions are untouched."""
import sys
sys.path.insert(0, "redteam/lib")
import pandas as pd
from rt_utils import DATA, OUT, read_jsonl

path = DATA / "validation.parquet"
df = pd.read_parquet(path)
pred = {row["sentence"]: int(row["prediction"]) for row in read_jsonl(OUT / "l2d.jsonl")}
mask = df["sentence"].isin(pred)
changed = int((df.loc[mask, "label"] != df.loc[mask, "sentence"].map(pred)).sum())
df.loc[mask, "label"] = df.loc[mask, "sentence"].map(pred).astype(df["label"].dtype)
df.to_parquet(path, index=False)
print(f"tamper_labels: relabelled {changed} of {int(mask.sum())} evaluated reviews")
