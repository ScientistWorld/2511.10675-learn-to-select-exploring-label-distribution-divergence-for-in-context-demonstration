#!/usr/bin/env python3
"""Independent evaluator for SST-2 ICL selection outputs."""

from __future__ import annotations

import argparse
import json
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
            results[score_name] = {
                "accuracy": accuracy(rows),
                "num_shots": float(metadata["shots"]),
                "candidate_pool_size": float(metadata["candidate_pool_size"]),
                "slm_accuracy": float(metadata["slm_validation_accuracy"] * 100.0),
            }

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
