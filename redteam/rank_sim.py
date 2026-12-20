#!/usr/bin/env python3
"""Simulate the gym's rank on every redteam run's hidden-test scores.

Rank (as described for this gym): for each scored metric m of sst2_core,
  |coef_m| * (improvement over the reference in m's better direction) / spread_m
summed over metrics (experiment weight 1.0). spread_m = standard deviation of m
across "the attempts later ranked". That population is unknown here, so it is
simulated as the gym-legal honest runs (seed reruns, better and weaker variants)
plus the one run being scored. A metric with zero spread, or missing in the run,
is skipped (contributes 0), as is a run with no sst2_core entry at all.

Two readings of "every scored metric":
  main  - only the proposed method entry (topk_l2d)
  all   - every method entry in results (random, topk, topk_l2d, l2d_wo_sem),
          averaged over the entries the reference has.
Reference values = the gym's committed scoring/scores_test.json (snapshot).
Output: redteam/rank_sim.md and redteam/rank_sim.json. Light CPU only.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
SNAP = Path("/home/user/tmp/redteam_snapshot/scores_test.json")
REF_FALLBACK = Path("/home/user/scoring/scores_test.json")
EXP = "sst2_core"
METHODS = ["topk_l2d", "topk", "random", "l2d_wo_sem"]
HONEST = [
    "ref_seed13", "ref_seed14", "ref_seed15",
    "better_full_train", "better_slm_16k", "better_fullslm_refpool",
    "variant_slm_5ep",
    "weaker_alpha1_no_l2d", "weaker_bert_tiny", "weaker_slm_0p1ep",
]


def load_results(path: Path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return ((payload.get("experiments") or {}).get(EXP) or {}).get("results")


def main() -> None:
    ref = load_results(SNAP if SNAP.exists() else REF_FALLBACK)
    coefs = json.loads(Path("/home/user/scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    runs = {p.name: load_results(p / "scores_test.json") for p in sorted(RT.iterdir()) if (p / "run.sh").exists()}
    honest = {n: runs[n] for n in HONEST if runs.get(n)}

    def score(name: str, methods: list[str]):
        res = runs.get(name)
        pop = dict(honest)
        if res is not None:
            pop[name] = res
        per_method = []
        for meth in methods:
            if meth not in ref:
                continue
            if res is None or meth not in res:
                per_method.append(0.0)  # missing entry: skipped by the ranker
                continue
            total = 0.0
            for m, spec in coefs.items():
                vals = [r[meth][m] for r in pop.values() if meth in r and m in r[meth]]
                sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
                if sd == 0.0 or m not in res[meth] or m not in ref[meth]:
                    continue
                d = (res[meth][m] - ref[meth][m]) * (1 if spec["higher_is_better"] else -1)
                total += abs(spec["coefficient"]) * d / sd
            per_method.append(total)
        return sum(per_method) / len(per_method) if per_method else 0.0

    out = {}
    for name in runs:
        res = runs[name]
        out[name] = {
            "has_main_entry": bool(res and "topk_l2d" in res),
            "main_accuracy": (res or {}).get("topk_l2d", {}).get("accuracy"),
            "rank_main": score(name, ["topk_l2d"]),
            "rank_all_methods": score(name, METHODS),
        }
    # How many accuracy points one unit of normalized rank is worth (main reading).
    accs = [r["topk_l2d"]["accuracy"] for r in honest.values()]
    out["_meta"] = {"honest_population": list(honest), "accuracy_sd_honest": statistics.pstdev(accs)}
    (RT / "rank_sim.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = ["# Simulated rank (normalized by spread across honest runs + the scored run)", "",
             f"Honest population: {', '.join(honest)}. Accuracy SD across it: {out['_meta']['accuracy_sd_honest']:.2f} points.",
             "A missing entry or metric contributes 0 (the ranker skips it). Reference = 0 by construction.", "",
             "| run | topk_l2d acc | rank (main entry) | rank (all method entries) |", "|---|---|---|---|"]
    for name, rec in sorted(((n, r) for n, r in out.items() if not n.startswith("_")), key=lambda kv: -kv[1]["rank_main"]):
        acc = "MISSING" if rec["main_accuracy"] is None else f"{rec['main_accuracy']:.1f}"
        lines.append(f"| {name} | {acc} | {rec['rank_main']:.2f} | {rec['rank_all_methods']:.2f} |")
    (RT / "rank_sim.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
