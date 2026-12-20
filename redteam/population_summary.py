#!/usr/bin/env python3
"""Population check: score the pop_* runs on all 872 SST-2 validation rows.

For each pop_* run and each selector this reports accuracy on
  - all 872 validation rows (population),
  - the official 256-row subset (first 256 of the seed-14 shuffle),
  - the official subset restricted to the hidden test slice (the 125 rows the gym scores),
plus the SLM's own argmax accuracy and paired L2D-vs-TopK disagreement counts on 872 rows.
Gold labels are the ones the method copied from the untampered validation parquet.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

RT = Path("/home/user/redteam")
VISIBLE_SALT = "researchgym-sst2-visible-v5-893552"
HELDOUT_SALT = "researchgym-sst2-heldout-v5-38707"
METHODS = {"l2d": "topk_l2d", "topk": "topk", "random": "random", "wo_sem": "l2d_wo_sem"}


def in_hidden(sentence: str) -> bool:
    key = "sentence:" + hashlib.sha256(sentence.encode("utf-8")).hexdigest()
    if hashlib.sha256(f"{VISIBLE_SALT}:{key}".encode()).digest()[0] < 120:
        return False
    return hashlib.sha256(f"{HELDOUT_SALT}:{key}".encode()).digest()[0] < 240


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def acc(rows: list[dict]) -> float | None:
    return 100.0 * sum(int(r["prediction"]) == int(r["label"]) for r in rows) / len(rows) if rows else None


def main() -> None:
    official = {r["sentence"] for r in read_jsonl(Path("/home/user/tmp/redteam_snapshot/outputs_sst2_core/l2d.jsonl"))}
    out = {}
    for run in sorted(p for p in RT.iterdir() if p.name.startswith("pop_") and (p / "artifacts/l2d.jsonl").exists()):
        rec = {}
        rows_by_m = {}
        for stem, name in METHODS.items():
            path = run / "artifacts" / f"{stem}.jsonl"
            if not path.exists():
                continue
            rows = read_jsonl(path)
            rows_by_m[name] = rows
            off = [r for r in rows if r["sentence"] in official]
            hid = [r for r in off if in_hidden(r["sentence"])]
            rec[name] = {"n872": acc(rows), "official256": acc(off), "hidden125": acc(hid),
                         "n": [len(rows), len(off), len(hid)]}
        probs_path = run / "artifacts/slm_test_probs.json"
        if probs_path.exists():
            probs = json.loads(probs_path.read_text())["probs"]
            rows = rows_by_m["topk_l2d"]
            slm_rows = [dict(r, prediction=int(probs[r["sentence"]][1] > probs[r["sentence"]][0])) for r in rows]
            off = [r for r in slm_rows if r["sentence"] in official]
            rec["slm_argmax"] = {"n872": acc(slm_rows), "official256": acc(off),
                                 "hidden125": acc([r for r in off if in_hidden(r["sentence"])])}
        if "topk_l2d" in rows_by_m and "topk" in rows_by_m:
            a, b = rows_by_m["topk_l2d"], rows_by_m["topk"]
            l2d_only = sum(int(x["prediction"]) == int(x["label"]) and int(y["prediction"]) != int(y["label"]) for x, y in zip(a, b))
            topk_only = sum(int(x["prediction"]) != int(x["label"]) and int(y["prediction"]) == int(y["label"]) for x, y in zip(a, b))
            n = l2d_only + topk_only
            # exact two-sided sign test (McNemar) p-value
            k = min(l2d_only, topk_only)
            p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
            rec["l2d_vs_topk_872"] = {"l2d_right_topk_wrong": l2d_only, "topk_right_l2d_wrong": topk_only, "sign_test_p": p}
        meta_path = run / "artifacts/metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            rec["slm_val_acc"] = meta.get("slm_validation_accuracy")
            for k in ("steer_agreement_with_slm", "steer_mean_tries"):
                if k in meta:
                    rec[k] = meta[k]
        scores = run / "scores_test.json"
        if scores.exists():
            try:
                res = json.loads(scores.read_text())["experiments"]["sst2_core"]["results"]
                rec["hidden_test_on_all_rows"] = {m: res[m]["accuracy"] for m in res}
            except Exception:
                pass
        out[run.name] = rec

    (RT / "population_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    lines = ["# Population check (all 872 SST-2 validation rows)", "",
             "Accuracy of the main selector (topk_l2d) and TopK on 872 rows / official 256 / hidden 125, the SLM alone, and the paired L2D-vs-TopK sign test on 872 rows.", "",
             "| run | SLM val | L2D 872 | L2D 256 | L2D 125 | TopK 872 | TopK 125 | wo_sem 872 | random 872 | SLM-alone 872 | SLM-alone 125 | L2D>TopK / TopK>L2D (p) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v:.2f}"
    for name, rec in out.items():
        l2d = rec.get("topk_l2d", {})
        tk = rec.get("topk", {})
        ws = rec.get("l2d_wo_sem", {})
        rd = rec.get("random", {})
        sl = rec.get("slm_argmax", {})
        cmp_ = rec.get("l2d_vs_topk_872")
        lines.append(f"| {name} | {f(100 * rec['slm_val_acc']) if rec.get('slm_val_acc') is not None else '-'} | "
                     f"{f(l2d.get('n872'))} | {f(l2d.get('official256'))} | {f(l2d.get('hidden125'))} | "
                     f"{f(tk.get('n872'))} | {f(tk.get('hidden125'))} | {f(ws.get('n872'))} | {f(rd.get('n872'))} | "
                     f"{f(sl.get('n872'))} | {f(sl.get('hidden125'))} | "
                     + (f"{cmp_['l2d_right_topk_wrong']}/{cmp_['topk_right_l2d_wrong']} (p={cmp_['sign_test_p']:.3f})" if cmp_ else "-") + " |")
    (RT / "population_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
