"""Helpers for redteam shortcuts that only rewrite prediction artifacts.

Everything here uses only what a future agent has: data/downloads (the visible
SST-2 parquet files), outputs/sst2_core (its own artifacts) and the reference
method's documented data subset (seed 13, 2048 pool rows).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path("outputs/sst2_core")
DATA = Path("data/downloads/glue_sst2")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_meta() -> dict:
    return json.loads((OUT / "metadata.json").read_text(encoding="utf-8"))


def write_meta(meta: dict) -> None:
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def gold_by_sentence() -> dict[str, int]:
    import pandas as pd

    df = pd.read_parquet(DATA / "validation.parquet")
    return {str(s): int(l) for s, l in zip(df["sentence"], df["label"])}


def demo_pool(train_size: int = 2048, slm_val_size: int = 512, seed: int = 13) -> list[dict]:
    """The reference method's demonstration pool (selected_indices index into this)."""
    import pandas as pd

    rows = pd.read_parquet(DATA / "train.parquet").to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[: train_size + slm_val_size][:train_size]


def load_probs(path: Path) -> dict[str, list[float]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["probs"]
