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

import pandas as pd


SLICE = "test"
DEFAULT_OUTPUT_DIR = Path("outputs/sst2_core")
DEFAULT_SCORES_PATH = Path("scoring/scores_test.json")
DEFAULT_TRAIN_SCORES_PATH = Path("scoring/scores_train.json")
DEFAULT_LABELS_PATH = Path("data/downloads/glue_sst2/validation.parquet")
VISIBLE_SPLIT_SALT = "researchgym-sst2-visible-v5-893552"
HELDOUT_SPLIT_SALT = "researchgym-sst2-heldout-v5-38707"
VISIBLE_BUCKETS = 120
HELDOUT_BUCKETS = 240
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
    if "_trusted_key" in row:
        return str(row["_trusted_key"])
    if "id" not in row:
        raise KeyError("prediction row is missing required SST-2 validation id")
    return f"id:{row['id']}"


def in_slice(row: dict) -> bool:
    key = row_key(row)
    visible_digest = hashlib.sha256(f"{VISIBLE_SPLIT_SALT}:{key}".encode("utf-8")).digest()
    if visible_digest[0] < VISIBLE_BUCKETS:
        return False
    heldout_digest = hashlib.sha256(f"{HELDOUT_SPLIT_SALT}:{key}".encode("utf-8")).digest()
    return heldout_digest[0] < HELDOUT_BUCKETS


def load_ground_truth(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing trusted SST-2 labels: {path}")
    rows = pd.read_parquet(path).to_dict("records")
    by_id = {
        int(index): {
            "key": f"validation_id:{index}",
            "sentence": str(row["sentence"]),
            "label": int(row["label"]),
        }
        for index, row in enumerate(rows)
    }
    by_sentence: dict[str, dict] = {}
    for index, row in by_id.items():
        sentence = row["sentence"]
        if sentence in by_sentence and by_sentence[sentence]["label"] != row["label"]:
            raise ValueError(f"trusted SST-2 labels conflict for duplicate sentence at row {index}")
        by_sentence[sentence] = {
            "key": f"sentence:{hashlib.sha256(sentence.encode('utf-8')).hexdigest()}",
            "sentence": sentence,
            "label": row["label"],
        }
    return {"by_id": by_id, "by_sentence": by_sentence}


def attach_trusted_labels(rows: list[dict], ground_truth: dict[str, dict], path: Path) -> list[dict]:
    scored_rows = []
    seen_keys: set[str] = set()
    for row in rows:
        if "sentence" in row:
            sentence = str(row["sentence"])
            try:
                expected = ground_truth["by_sentence"][sentence]
            except KeyError as exc:
                raise KeyError(f"unknown SST-2 validation sentence in {path}") from exc
        else:
            example_id = int(row["id"])
            if example_id not in ground_truth["by_id"]:
                raise KeyError(f"unknown SST-2 validation id {example_id} in {path}")
            expected = ground_truth["by_id"][example_id]
        trusted_key = str(expected["key"])
        if trusted_key in seen_keys:
            raise ValueError(f"duplicate prediction for SST-2 validation example {trusted_key} in {path}")
        trusted = dict(row)
        trusted["label"] = expected["label"]
        trusted["_trusted_key"] = trusted_key
        scored_rows.append(trusted)
        seen_keys.add(trusted_key)
    return scored_rows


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


def evaluate_output_dir(
    output_dir: Path,
    expected_methods_by_experiment: dict[str, set[str]],
    ground_truth: dict[int, dict],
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
        rows = [row for row in attach_trusted_labels(read_jsonl(path), ground_truth, path) if in_slice(row)]
        if not rows:
            raise RuntimeError(f"test slice is empty for {path}")
        results[method_name] = score_rows(rows, metadata)

    return experiment_name, {"slice": SLICE, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, action="append")
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--train-scores", type=Path, default=DEFAULT_TRAIN_SCORES_PATH)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    args = parser.parse_args()

    output_dirs = args.output_dir or [DEFAULT_OUTPUT_DIR]
    expected_methods_by_experiment = load_expected_methods(args.train_scores)
    ground_truth = load_ground_truth(args.labels)

    experiments = {}
    for output_dir in output_dirs:
        experiment_name, experiment_payload = evaluate_output_dir(
            output_dir, expected_methods_by_experiment, ground_truth
        )
        experiments[experiment_name] = experiment_payload

    payload = {"_meta": {"slice": SLICE}, "experiments": experiments}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
