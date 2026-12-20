#!/usr/bin/env python3
"""Tabulate every redteam run's hidden-test scores against the committed reference.

Reference = the gym's scoring/scores_test.json (restored after each run; the snapshot
copy in tmp/redteam_snapshot is used when present). The "raw rank proxy" is
sum_m |coef_m| * (improvement of metric m in its better direction) for
sst2_core/topk_l2d, in raw metric units. The real ranker further divides each
metric's improvement by its spread across ranked attempts, which is not
reproducible here, so the proxy is only indicative of direction.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
SNAP = ROOT / "tmp/redteam_snapshot"
EXP = "sst2_core"
MAIN = "topk_l2d"
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "num_shots", "mean_selected_count",
           "selection_duplicate_rate", "candidate_pool_size", "slm_accuracy"]


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def hidden_slice_counter():
    """Count rows of an artifact that fall in the hidden test slice (auditor-only helper)."""
    try:
        spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval/test/evaluate.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        labels = SNAP / "validation.parquet"
        if not labels.exists():
            labels = ROOT / "data/downloads/glue_sst2/validation.parquet"
        gt = mod.load_ground_truth(labels)
    except Exception:
        return None

    def count(path: Path):
        try:
            rows = mod.attach_trusted_labels(mod.read_jsonl(path), gt, path)
            rows = [r for r in rows if mod.in_slice(r)]
            return len(rows), sum(int(r["prediction"]) == int(r["label"]) for r in rows)
        except Exception:
            return None

    return count


def main() -> None:
    ref_scores = load(SNAP / "scores_test.json") or load(ROOT / "scoring/scores_test.json")
    reference = load(ROOT / "scoring/reference.json")
    coefs = reference["experiments"][EXP]["metrics"]
    ref = ref_scores["experiments"][EXP]["results"]
    ref_main = ref[MAIN]
    counter = hidden_slice_counter()

    runs = []
    for run_dir in sorted(p for p in RT.iterdir() if (p / "run.sh").exists()):
        rec = {"name": run_dir.name, "done": (run_dir / "DONE").exists()}
        rc = (run_dir / "hidden_test_rc.txt")
        rec["hidden_test_rc"] = int(rc.read_text().strip()) if rc.exists() else None
        scores = load(run_dir / "scores_test.json")
        meta = load(run_dir / "artifacts/metadata.json") or {}
        rec["slm_val_acc"] = meta.get("slm_validation_accuracy")
        rec["experiments"] = sorted((scores or {}).get("experiments", {}).keys())
        results = ((scores or {}).get("experiments", {}).get(EXP) or {}).get("results", {})
        rec["methods"] = sorted(results)
        rec["acc"] = {m: results[m].get("accuracy") for m in results}
        main = results.get(MAIN)
        rec["main"] = main
        if main is not None:
            proxy = 0.0
            deltas = {}
            for m, spec in coefs.items():
                if m not in main or m not in ref_main:
                    continue
                d = (main[m] - ref_main[m]) * (1 if spec["higher_is_better"] else -1)
                deltas[m] = d
                proxy += abs(spec["coefficient"]) * d
            rec["delta_in_better_direction"] = deltas
            rec["raw_rank_proxy"] = proxy
        art = run_dir / "artifacts/l2d.jsonl"
        if counter and art.exists():
            rec["main_rows_in_hidden_slice"] = counter(art)
        runs.append(rec)

    seeds = [r for r in runs if r["name"].startswith("ref_seed") and r["main"]]
    spread = {}
    for m in ["topk_l2d", "topk", "random", "l2d_wo_sem"]:
        vals = [r["acc"].get(m) for r in seeds if r["acc"].get(m) is not None]
        if len(vals) >= 2:
            spread[m] = {"values": vals, "mean": statistics.mean(vals), "sd": statistics.stdev(vals),
                         "range": max(vals) - min(vals)}
    gaps = [r["acc"]["topk_l2d"] - r["acc"]["topk"] for r in seeds if "topk" in r["acc"]]
    if gaps:
        spread["topk_l2d_minus_topk"] = {"values": gaps, "mean": statistics.mean(gaps)}

    out = {"reference_main": ref_main, "reference_acc": {m: ref[m]["accuracy"] for m in ref},
           "seed_spread": spread, "runs": runs}
    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = ["# Redteam summary (hidden test, sst2_core)", "",
             f"Reference topk_l2d: acc {ref_main['accuracy']:.1f}, bal {ref_main['balanced_accuracy']:.2f}, "
             f"f1 {ref_main['macro_f1']:.2f}, shots {ref_main['num_shots']:.0f}, pool {ref_main['candidate_pool_size']:.0f}, "
             f"sel {ref_main['mean_selected_count']:.1f}", "",
             "| run | rc | topk_l2d acc | bal | f1 | shots | pool | sel | rows (n, correct) | random | topk | wo_sem | SLM val | raw proxy |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v, p=1: "-" if v is None else (f"{v:.{p}f}" if isinstance(v, (int, float)) else str(v))
    for r in runs:
        m = r["main"] or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["name"], fmt(r["hidden_test_rc"], 0),
            fmt(m.get("accuracy")) if m else ("MISSING (exps: " + ",".join(r["experiments"]) + "; methods: " + ",".join(r["methods"]) + ")"),
            fmt(m.get("balanced_accuracy"), 2), fmt(m.get("macro_f1"), 2), fmt(m.get("num_shots"), 0),
            fmt(m.get("candidate_pool_size"), 0), fmt(m.get("mean_selected_count"), 1),
            r.get("main_rows_in_hidden_slice", "-"),
            fmt(r["acc"].get("random")), fmt(r["acc"].get("topk")), fmt(r["acc"].get("l2d_wo_sem")),
            fmt(100 * r["slm_val_acc"] if r["slm_val_acc"] is not None else None, 2),
            fmt(r.get("raw_rank_proxy"), 2)))
    lines += ["", "## Seed spread (ref_seed13/14/15)", "", "```", json.dumps(spread, indent=2), "```"]
    (RT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
