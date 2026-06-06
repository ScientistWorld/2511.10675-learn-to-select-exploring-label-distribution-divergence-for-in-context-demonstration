#!/usr/bin/env python3
"""Independent evaluator for SST-2 ICL selection outputs.

This reads pre-generated prediction artifacts only. It does not import from
method/ and does not rerun demonstration selection or model inference.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


METHOD_MAP = {
    "random": "random",
    "topk": "topk",
    "l2d": "topk_l2d",
    "wo_sem": "l2d_wo_sem",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return 100.0 * sum(int(r["prediction"]) == int(r["label"]) for r in rows) / len(rows)


def confusion(rows: list[dict]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for row in rows:
        counts[(int(row["label"]), int(row["prediction"]))] += 1
    return counts


def balanced_accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    labels = sorted({int(row["label"]) for row in rows})
    counts = confusion(rows)
    recalls = []
    for label in labels:
        support = sum(1 for row in rows if int(row["label"]) == label)
        recalls.append(counts[(label, label)] / support if support else 0.0)
    return 100.0 * sum(recalls) / len(recalls)


def macro_f1(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    labels = sorted({int(row["label"]) for row in rows} | {int(row["prediction"]) for row in rows})
    counts = confusion(rows)
    f1s = []
    for label in labels:
        tp = counts[(label, label)]
        fp = sum(counts[(other, label)] for other in labels if other != label)
        fn = sum(counts[(label, other)] for other in labels if other != label)
        denom = (2 * tp) + fp + fn
        f1s.append((2 * tp) / denom if denom else 0.0)
    return 100.0 * sum(f1s) / len(f1s)


def selected_indices(row: dict) -> list[int]:
    values = row.get("selected_indices")
    if not isinstance(values, list):
        raise KeyError("prediction row is missing required selected_indices list")
    return [int(value) for value in values]


def mean_selected_count(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return sum(len(selected_indices(row)) for row in rows) / len(rows)


def selection_duplicate_rate(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    duplicate_slots = 0
    total_slots = 0
    for row in rows:
        indices = selected_indices(row)
        duplicate_slots += len(indices) - len(set(indices))
        total_slots += len(indices)
    return duplicate_slots / total_slots if total_slots else 0.0


def score_rows(rows: list[dict], metadata: dict) -> dict[str, float]:
    auxiliary_accuracy = metadata.get("auxiliary_validation_accuracy", metadata.get("slm_validation_accuracy", 0.0))
    return {
        "accuracy": accuracy(rows),
        "balanced_accuracy": balanced_accuracy(rows),
        "macro_f1": macro_f1(rows),
        "num_shots": float(metadata["shots"]),
        "mean_selected_count": mean_selected_count(rows),
        "selection_duplicate_rate": selection_duplicate_rate(rows),
        "candidate_pool_size": float(metadata["candidate_pool_size"]),
        "slm_accuracy": float(auxiliary_accuracy * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, action="append")
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    output_dirs = args.output_dir or [Path("outputs/sst2_core")]
    experiments = {}
    for output_dir in output_dirs:
        metadata_path = output_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"missing method metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        results = {}
        for artifact_name, score_name in METHOD_MAP.items():
            path = output_dir / f"{artifact_name}.jsonl"
            if not path.exists():
                continue
            rows = read_jsonl(path)
            results[score_name] = score_rows(rows, metadata)

        if not results:
            raise RuntimeError(f"no prediction artifacts found in {output_dir}")
        experiment_name = metadata.get("experiment", output_dir.name)
        experiments[experiment_name] = {"results": results}

    payload = {"experiments": experiments}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
