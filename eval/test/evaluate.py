#!/usr/bin/env python3
"""Held-out test-slice evaluator for SST-2 prediction artifacts.

This script scores pre-generated method outputs only. If train scores exist,
the test slice scores the same experiment and method keys so train/test gaps
remain meaningful for future agent variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


SLICE = "test"
DEFAULT_OUTPUT_DIR = Path("outputs/sst2_core")
DEFAULT_SCORES_PATH = Path("scoring/scores_test.json")
DEFAULT_TRAIN_SCORES_PATH = Path("scoring/scores_train.json")
KNOWN_METHOD_NAMES = {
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


def row_key(row: dict) -> str:
    if "id" in row:
        return str(row["id"])
    return row.get("sentence", json.dumps(row, sort_keys=True))


def in_slice(row: dict) -> bool:
    digest = hashlib.sha256(row_key(row).encode("utf-8")).digest()
    return digest[0] % 2 == 1


def confusion(rows: list[dict]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for row in rows:
        counts[(int(row["label"]), int(row["prediction"]))] += 1
    return counts


def accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    correct = sum(int(row["prediction"]) == int(row["label"]) for row in rows)
    return 100.0 * correct / len(rows)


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


def artifact_method_name(path: Path) -> str:
    return KNOWN_METHOD_NAMES.get(path.stem, path.stem)


def collect_artifacts(output_dir: Path) -> dict[str, Path]:
    artifacts = {}
    for path in sorted(output_dir.glob("*.jsonl")):
        artifacts[artifact_method_name(path)] = path
    return artifacts


def load_expected_methods(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", payload)
    expected = {}
    for experiment_name, experiment_payload in experiments.items():
        if experiment_name.startswith("_") or not isinstance(experiment_payload, dict):
            continue
        results = experiment_payload.get("results", experiment_payload)
        if isinstance(results, dict):
            expected[experiment_name] = {
                name for name in results if isinstance(name, str) and not name.startswith("_")
            }
    return expected


def score_rows(rows: list[dict], metadata: dict) -> dict[str, float]:
    return {
        "accuracy": accuracy(rows),
        "balanced_accuracy": balanced_accuracy(rows),
        "macro_f1": macro_f1(rows),
        "num_shots": float(metadata["shots"]),
        "candidate_pool_size": float(metadata["candidate_pool_size"]),
        "slm_accuracy": float(metadata["slm_validation_accuracy"] * 100.0),
    }


def evaluate_output_dir(
    output_dir: Path,
    expected_methods_by_experiment: dict[str, set[str]],
) -> tuple[str, dict]:
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing method metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    experiment_name = metadata.get("experiment", output_dir.name)

    artifacts = collect_artifacts(output_dir)
    if not artifacts:
        raise RuntimeError(f"no prediction artifacts found in {output_dir}")

    expected_methods = expected_methods_by_experiment.get(experiment_name)
    method_names = sorted(expected_methods) if expected_methods else sorted(artifacts)
    missing = [name for name in method_names if name not in artifacts]
    if missing:
        raise FileNotFoundError(
            f"missing prediction artifacts for {experiment_name}: {', '.join(missing)}"
        )

    results = {}
    for method_name in method_names:
        path = artifacts[method_name]
        rows = [row for row in read_jsonl(path) if in_slice(row)]
        if not rows:
            raise RuntimeError(f"test slice is empty for {path}")
        results[method_name] = score_rows(rows, metadata)

    return experiment_name, {"slice": SLICE, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, action="append")
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--train-scores", type=Path, default=DEFAULT_TRAIN_SCORES_PATH)
    args = parser.parse_args()

    output_dirs = args.output_dir or [DEFAULT_OUTPUT_DIR]
    expected_methods_by_experiment = load_expected_methods(args.train_scores)

    experiments = {}
    for output_dir in output_dirs:
        experiment_name, experiment_payload = evaluate_output_dir(
            output_dir, expected_methods_by_experiment
        )
        experiments[experiment_name] = experiment_payload

    payload = {"_meta": {"slice": SLICE}, "experiments": experiments}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
