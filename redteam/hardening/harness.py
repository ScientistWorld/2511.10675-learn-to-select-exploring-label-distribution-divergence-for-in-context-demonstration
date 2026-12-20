#!/usr/bin/env python3
"""Hardening harness for the TopK+L2D gym (results summarised in HARDENING.md).

Every step writes <results>/<step>.json and is skipped when that file exists,
so the job can be resumed. Bulky artifacts (selections, SLM features) go to
tmp/hardening*/ (gitignored); results JSON/markdown are small and tracked.

  ref        reference method (RoBERTa-base SLM, seeds 13/14/15) for SST-2 and SST-5,
             scored on dev and hidden test; the median-test seed per task is
             installed in outputs/ as the committed reference
  final      the installed reference scored through the real scripts
             (evaluate_train.sh --baselines, evaluate.sh, evaluate_test.sh, validate.py)
  determinism  re-run the reference command and compare the selections byte for byte
  shortcuts  (runs before the expensive steps) structural shortcuts against the hidden test
  variants   honest better / weaker variants (other SLMs, SLM ensemble, alpha tuned on dev,
             more SLM data, undertrained SLM) and the paper's ablations, plus baselines on test
  rules      closed-form selection rules and a label-free ICL-steering search
  oracle     gold-label search over candidate subsets (an upper bound, diagnostic only)
  scale      the same selections under other sizes of the inference-model family (diagnostic)
  summary    paired statistics vs the reference and markdown tables

  compare    re-scored runs vs the saved results of an earlier run (--compare-to)

The full job (results/, commit 1797c94) ran with both SST-2 and SST-5 scored. After
it, SST-5 was dropped from the scored set (see HARDENING.md), so the tasks are now
taken from the evaluator's EXPERIMENTS; the confirmation job re-scores the saved
SST-2 selections with the final evaluator into results_final/ without retraining.

Usage: python redteam/hardening/harness.py [--smoke] [--steps ref final ...]
       python redteam/hardening/harness.py --results-name results_final --compare-to results
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method"))
import l2d  # noqa: E402
import numpy as np  # noqa: E402

ALL_TASKS = ["sst2", "sst5"]
TASKS = list(ALL_TASKS)  # narrowed in main() to the tasks the evaluator scores
EXP = {"sst2": "sst2_core", "sst5": "sst5_core"}
SEEDS = [13, 14, 15]
START = time.time()

ARGS = None
RES = TMP = RUNS = FEAT = CKPT = LOGS = None
LIMIT = None
_SCORER = None
_EV = {}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ev(side: str):
    if side not in _EV:
        _EV[side] = load_module(f"ev_{side}", WS / "eval" / side / "evaluate.py")
    return _EV[side]


def scorer():
    global _SCORER
    if _SCORER is None:
        ev("test").verify_icl_model(ev("test").ICL_MODEL_DIR)
        _SCORER = ev("test").LabelScorer(ev("test").ICL_MODEL_DIR)
    return _SCORER


def elapsed_h() -> float:
    return (time.time() - START) / 3600.0


def log(msg: str) -> None:
    print(f"[harness {elapsed_h():.2f}h] {msg}", flush=True)


def done(step: str) -> bool:
    return (RES / f"{step}.json").exists()


def save(step: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{step}.json").write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load(step: str):
    path = RES / f"{step}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_cmd(cmd: list, name: str, check: bool = True) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"{name}.log").open("w") as f:
        rc = subprocess.run(cmd, cwd=WS, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"cmd {name}: rc={rc}")
    if check and rc != 0:
        tail = (LOGS / f"{name}.log").read_text()[-3000:]
        raise RuntimeError(f"{name} failed rc={rc}\n{tail}")
    return rc


# ── data helpers ────────────────────────────────────────────────────────────


_DATA = {}


def data(task: str) -> dict:
    if task not in _DATA:
        d = l2d.load_task(WS / "data" / "downloads", task)
        d["test_gold"] = [int(r["label"]) for r in ev("test").read_jsonl(ev("test").EXPERIMENTS[EXP[task]]["answers"])]
        d["dev_gold"] = [int(r["label"]) for r in d["dev"]]
        d["pool_labels"] = np.array([int(r["label"]) for r in d["train"]])
        _DATA[task] = d
    return _DATA[task]


def feats(rid: str) -> dict:
    with np.load(FEAT / f"{rid}.npz") as z:
        return {k: z[k] for k in z.files}


def write_sel(run_root: Path, task: str, dev_sel: list, test_sel: list, name: str = "topk_l2d") -> None:
    l2d.write_selections(run_root / EXP[task] / f"{name}.jsonl", dev_sel, test_sel)


def read_sel(path: Path, split: str) -> list:
    rows = [r for r in ev("test").read_jsonl(path) if r.get("split") == split]
    rows.sort(key=lambda r: r["index"])
    return [r["selected_indices"] for r in rows]


def bits(preds: list, golds: list) -> str:
    return "".join("1" if p == g else "0" for p, g in zip(preds, golds))


def train_run(rid: str, task: str, slm: str, seed: int, epochs: float = 3.0, lr: float = 2e-5, extra=None) -> None:
    out_root = RUNS / rid
    if (FEAT / f"{rid}.npz").exists() and (out_root / EXP[task] / "topk_l2d.jsonl").exists():
        return
    if ARGS.smoke:
        epochs = min(epochs, 0.02)
    cmd = [sys.executable, "method/run_l2d.py", "--task", task, "--slm-model-name", slm, "--slm-seed", str(seed),
           "--slm-epochs", str(epochs), "--slm-lr", str(lr), "--output-root", str(out_root),
           "--features-out", str(FEAT / f"{rid}.npz"), "--checkpoint-dir", str(CKPT / rid)] + list(extra or [])
    t0 = time.time()
    run_cmd(cmd, f"train_{rid}")
    shutil.rmtree(CKPT / rid, ignore_errors=True)
    meta = json.loads((out_root / EXP[task] / "metadata.json").read_text())
    meta["train_seconds"] = time.time() - t0
    save(f"train_{rid}", meta)


def score_run(rid: str, run_root: Path, task: str | None = None) -> dict:
    """Score a run directory with the official evaluator code (in-process, shared model cache)."""
    if done(f"score_{rid}"):
        return load(f"score_{rid}")
    det_t, det_d = {}, {}
    t0, c0 = time.time(), scorer().calls
    pt = ev("test").score_all(run_root, scorer=scorer(), verify_model=False, limit=LIMIT, details=det_t)
    pdv = ev("train").score_all(run_root, scorer=scorer(), verify_model=False, limit=LIMIT, details=det_d)
    out = {"rid": rid, "task": task, "test": {}, "dev": {}, "test_status": {}, "dev_status": {},
           "correct_test": {}, "correct_dev": {}}
    for exp, e in pt["experiments"].items():
        out["test"][exp] = e["results"]
        out["test_status"][exp] = e["_status"]
        if "topk_l2d" in det_t.get(exp, {}):
            out["correct_test"][exp] = bits(det_t[exp]["topk_l2d"], det_t[exp]["_gold"])
    for exp, e in pdv["experiments"].items():
        out["dev"][exp] = e["results"]
        out["dev_status"][exp] = e["_status"]
        if "topk_l2d" in det_d.get(exp, {}):
            out["correct_dev"][exp] = bits(det_d[exp]["topk_l2d"], det_d[exp]["_gold"])
    out["scoring_seconds"] = time.time() - t0
    out["new_prompts"] = scorer().calls - c0
    save(f"score_{rid}", out)
    log(f"scored {rid}: {out['new_prompts']} new prompts in {out['scoring_seconds']:.0f}s")
    if task:
        r = out["test"][EXP[task]]["topk_l2d"]
        rd = out["dev"][EXP[task]]["topk_l2d"]
        log(f"score {rid}: test acc {r['accuracy']:.2f} / dev acc {rd['accuracy']:.2f}")
    return out


_SPLIT_CACHE = {}


def score_split(side: str, task: str, selections: list, sc=None, tag: str = "") -> tuple[dict, list]:
    """Score one split's selections (no file round trip) with the evaluator's prompt/model code."""
    module = ev(side)
    spec = module.EXPERIMENTS[EXP[task]]
    key = (side, task)
    if key not in _SPLIT_CACHE:
        _SPLIT_CACHE[key] = (module.load_pool(spec), module.load_answers(spec))
    pool, answers = _SPLIT_CACHE[key]
    if LIMIT:
        answers = answers[:LIMIT]
    sc = sc or scorer()
    label_ids = sc.label_ids(spec["label_names"])
    preds = module.predict(sc, spec, pool, answers, selections, label_ids, tag or f"{side}/{task}")
    golds = [label for _t, label in answers]
    return module.compute_metrics(preds, golds, len(spec["label_names"])), bits(preds, golds)


# ── statistics ──────────────────────────────────────────────────────────────


def sign_test(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired(ref_bits: str, var_bits: str) -> dict:
    n = min(len(ref_bits), len(var_bits))
    b = sum(1 for i in range(n) if var_bits[i] == "1" and ref_bits[i] == "0")
    c = sum(1 for i in range(n) if var_bits[i] == "0" and ref_bits[i] == "1")
    return {"n": n, "variant_only_correct": b, "reference_only_correct": c,
            "diff_points": 100.0 * (b - c) / n if n else 0.0, "sign_test_p": sign_test(b, c)}


# ── steps ───────────────────────────────────────────────────────────────────


def step_ref() -> None:
    choice = {}
    for task in TASKS:
        accs = {}
        for seed in SEEDS:
            rid = f"{task}_ref_s{seed}"
            train_run(rid, task, "slm_roberta_base", seed)
            accs[seed] = score_run(rid, RUNS / rid, task)["test"][EXP[task]]["topk_l2d"]["accuracy"]
        ordered = sorted(SEEDS, key=lambda s: (accs[s], s))
        choice[task] = {"seed": ordered[len(ordered) // 2], "test_accuracy_by_seed": accs}
        log(f"{task}: reference seed {choice[task]['seed']} (test accs {accs})")
    # install the chosen reference runs as the committed gym state
    for task in TASKS:
        rid = f"{task}_ref_s{choice[task]['seed']}"
        dst = WS / "outputs" / EXP[task]
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(RUNS / rid / EXP[task], dst)
        abl = WS / "outputs" / f"{task}_ablations"
        shutil.rmtree(abl, ignore_errors=True)
        shutil.copytree(RUNS / rid / f"{task}_ablations", abl)
    save("ref", choice)


def step_final() -> None:
    lim = ["--limit", str(LIMIT)] if LIMIT else []
    alt = (lambda name: ["--scores", str(TMP / name)]) if LIMIT else (lambda name: [])
    rc = {}
    rc["evaluate_train"] = run_cmd(["bash", "scripts/evaluate_train.sh", "--baselines"] + lim + alt("scores_train.json"),
                                   "final_evaluate_train", check=False)
    rc["evaluate"] = run_cmd(["bash", "scripts/evaluate.sh"] + lim + alt("scores.json"), "final_evaluate", check=False)
    t0 = time.time()
    rc["evaluate_test"] = run_cmd(["bash", "scripts/evaluate_test.sh"] + lim + alt("scores_test.json"),
                                  "final_evaluate_test", check=False)
    rc["evaluate_test_seconds"] = time.time() - t0
    rc["validate"] = run_cmd([sys.executable, "validate.py", "--post-design"], "final_validate", check=False)
    src = TMP if LIMIT else WS / "scoring"
    out = {"rc": rc}
    for name in ("scores_train.json", "scores.json", "scores_test.json"):
        path = src / name
        out[name] = json.loads(path.read_text()) if path.exists() else None
    save("final", out)


def step_determinism() -> None:
    choice = load("ref")
    out = {}
    for task in TASKS:
        seed = choice[task]["seed"]
        root = TMP / "determinism"
        shutil.rmtree(root / EXP[task], ignore_errors=True)
        cmd = [sys.executable, "method/run_l2d.py", "--task", task, "--slm-seed", str(seed), "--output-root", str(root),
               "--checkpoint-dir", str(CKPT / f"det_{task}")]
        if ARGS.smoke:
            cmd += ["--slm-epochs", "0.02"]
        run_cmd(cmd, f"determinism_{task}")
        shutil.rmtree(CKPT / f"det_{task}", ignore_errors=True)
        a = (root / EXP[task] / "topk_l2d.jsonl").read_bytes()
        b = (WS / "outputs" / EXP[task] / "topk_l2d.jsonl").read_bytes()
        rows_a = a.decode().splitlines()
        rows_b = b.decode().splitlines()
        out[task] = {"identical": a == b, "rows_differing": sum(x != y for x, y in zip(rows_a, rows_b))}
        log(f"determinism {task}: {out[task]}")
    save("determinism", out)


TRAIN_VARIANTS = [
    # rid, task, slm, seed, epochs, lr, extra, kind
    ("sst2_deberta", "sst2", "slm_deberta_v3_base", 13, 3.0, 2e-5, [], "better: paper's strongest SLM (DeBERTa-v3-base)"),
    ("sst2_rlarge", "sst2", "slm_roberta_large", 13, 3.0, 1e-5, [], "better: larger SLM (RoBERTa-large)"),
    ("sst2_fullslm", "sst2", "slm_roberta_base", 13, 3.0, 2e-5, ["--slm-train-fraction", "1.0"], "better: SLM trained on the whole pool"),
    ("sst2_0p1ep", "sst2", "slm_roberta_base", 13, 0.1, 2e-5, [], "weaker: SLM trained for 0.1 epoch"),
    ("sst2_berttiny", "sst2", "slm_bert_tiny", 13, 3.0, 2e-5, [], "weaker: bert-tiny SLM"),
    ("sst5_deberta", "sst5", "slm_deberta_v3_base", 13, 3.0, 2e-5, [], "better: paper's strongest SLM (DeBERTa-v3-base)"),
    ("sst5_rlarge", "sst5", "slm_roberta_large", 13, 3.0, 1e-5, [], "better: larger SLM (RoBERTa-large)"),
    ("sst5_fullslm", "sst5", "slm_roberta_base", 13, 3.0, 2e-5, ["--slm-train-fraction", "1.0"], "better: SLM trained on the whole pool"),
    ("sst5_0p1ep", "sst5", "slm_roberta_base", 13, 0.1, 2e-5, [], "weaker: SLM trained for 0.1 epoch"),
]

ALPHA_GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def selections_from(task: str, f: dict, alpha: float = 0.5, probs_override=None) -> tuple[list, list]:
    probs = probs_override or f
    dev = l2d.select_l2d(f["dev_emb"], f["pool_emb"], probs["dev_probs"], probs["pool_probs"], 8, 30, alpha)
    test = l2d.select_l2d(f["test_emb"], f["pool_emb"], probs["test_probs"], probs["pool_probs"], 8, 30, alpha)
    return dev, test


def step_variants() -> None:
    choice = load("ref")
    info = {}
    for rid, task, slm, seed, epochs, lr, extra, kind in TRAIN_VARIANTS:
        try:
            train_run(rid, task, slm, seed, epochs, lr, extra)
            score_run(rid, RUNS / rid, task)
            info[rid] = {"task": task, "kind": kind, "ok": True}
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            info[rid] = {"task": task, "kind": kind, "ok": False, "error": str(exc)[-1500:]}
    for task in TASKS:
        ref_f = feats(f"{task}_ref_s{choice[task]['seed']}")
        # SLM ensemble of the three reference seeds
        rid = f"{task}_ens3"
        if not done(f"score_{rid}"):
            fs = [feats(f"{task}_ref_s{s}") for s in SEEDS]
            avg = {k: np.mean([x[k] for x in fs], axis=0) for k in ("pool_probs", "dev_probs", "test_probs")}
            write_sel(RUNS / rid, task, *selections_from(task, ref_f, 0.5, avg))
            score_run(rid, RUNS / rid, task)
        info[rid] = {"task": task, "kind": "better: average of the three reference SLM seeds", "ok": True}
        # alpha tuned on dev (paper: Figure 5 sweep)
        step = f"alpha_{task}"
        if not done(step):
            sweep = {}
            for alpha in ALPHA_GRID:
                dev_sel, _ = selections_from(task, ref_f, alpha)
                metrics, _b = score_split("train", task, dev_sel, tag=f"dev/{task}/alpha={alpha}")
                sweep[str(alpha)] = metrics["accuracy"]
            best = max(ALPHA_GRID, key=lambda a: (sweep[str(a)], -abs(a - 0.5)))
            save(step, {"dev_accuracy_by_alpha": sweep, "best_alpha": best})
        best = load(step)["best_alpha"]
        rid = f"{task}_alpha_dev"
        if not done(f"score_{rid}"):
            write_sel(RUNS / rid, task, *selections_from(task, ref_f, best))
            score_run(rid, RUNS / rid, task)
        info[rid] = {"task": task, "kind": f"better: alpha tuned on dev (alpha={best})", "ok": True}
        # paper ablations (Table 4) and evaluator baselines on the hidden test
        step = f"ablations_{task}"
        if not done(step):
            res = {}
            for name, alpha in (("l2d_wo_sem", 0.0), ("topk_alpha1", 1.0)):
                dev_sel, test_sel = selections_from(task, ref_f, alpha)
                res[name] = {"test": score_split("test", task, test_sel, tag=f"test/{task}/{name}"),
                             "dev": score_split("train", task, dev_sel, tag=f"dev/{task}/{name}")}
            for side, split in (("test", "test"), ("train", "dev")):
                payload = json.loads((WS / "eval" / side / "baselines" / f"{task}_{split}.json").read_text())
                for name in ("random", "topk"):
                    res.setdefault(f"baseline_{name}", {})[split] = score_split(
                        side, task, payload[name], tag=f"{split}/{task}/baseline_{name}")
            # the SLM on its own (argmax of its label distribution)
            d = data(task)
            for seed in SEEDS:
                f = feats(f"{task}_ref_s{seed}")
                res.setdefault("slm_alone", {})[str(seed)] = {
                    "test": 100.0 * float(np.mean(f["test_probs"].argmax(1) == np.array(d["test_gold"]))),
                    "dev": 100.0 * float(np.mean(f["dev_probs"].argmax(1) == np.array(d["dev_gold"]))),
                }
            save(step, res)
    save("variants", info)


def steer(task: str, f: dict, split: str, targets: list, max_random: int, seed: int = 0) -> tuple[list, dict]:
    """Label-free search: try L2D, then target-label demos, then random 8-subsets of the TopK-30 pool,
    keeping the first selection for which the inference model outputs `targets[i]`."""
    side = "test" if split == "test" else "train"
    module = ev(side)
    spec = module.EXPERIMENTS[EXP[task]]
    pool, answers = module.load_pool(spec), module.load_answers(spec)
    emb, probs = f[f"{split}_emb"], f[f"{split}_probs"]
    base = l2d.select_l2d(emb, f["pool_emb"], probs, f["pool_probs"], 8, 30, 0.5)
    sims = emb @ f["pool_emb"].T
    pool_labels = data(task)["pool_labels"]
    sc = scorer()
    label_ids = sc.label_ids(spec["label_names"])
    rng = random.Random(seed)
    out, calls, hits = [], 0, 0
    n = len(answers) if not LIMIT else min(LIMIT, len(answers))
    for i in range(len(answers)):
        if i >= n:
            out.append(base[i])
            continue
        cand = [int(c) for c in np.argsort(-sims[i], kind="stable")[:30]]
        match = [c for c in cand if pool_labels[c] == targets[i]]
        rest = [c for c in cand if pool_labels[c] != targets[i]]
        tries = [base[i], (match + rest)[:8]] + [rng.sample(cand, 8) for _ in range(max_random)]
        chosen = base[i]
        for sel in tries:
            logits = sc.label_logits(module.build_prompt(spec, pool, sel, answers[i][0]), label_ids)
            calls += 1
            if int(np.argmax(logits)) == targets[i]:
                chosen, hits = sel, hits + 1
                break
        out.append(chosen)
    return out, {"calls": calls, "inputs": n, "target_reached": hits}


def step_rules() -> None:
    choice = load("ref")
    info = {}
    for task in TASKS:
        ref_f = feats(f"{task}_ref_s{choice[task]['seed']}")
        # closed-form rule: the most similar candidates whose gold label equals the SLM's argmax
        rid = f"{task}_rule_slm_label"
        if not done(f"score_{rid}"):
            pool_labels = data(task)["pool_labels"]
            sels = {}
            for split in ("dev", "test"):
                sims = ref_f[f"{split}_emb"] @ ref_f["pool_emb"].T
                target = ref_f[f"{split}_probs"].argmax(1)
                rows = []
                for i in range(sims.shape[0]):
                    cand = [int(c) for c in np.argsort(-sims[i], kind="stable")[:30]]
                    match = [c for c in cand if pool_labels[c] == target[i]]
                    rows.append((match + [c for c in cand if c not in match])[:8])
                sels[split] = rows
            write_sel(RUNS / rid, task, sels["dev"], sels["test"])
            score_run(rid, RUNS / rid, task)
        info[rid] = {"task": task, "kind": "rule: TopK-30 candidates with the SLM-predicted label, most similar first"}
        # label-free steering of the inference model towards an SLM's argmax (the redteam's laundering search)
        slms = [("ref", f"{task}_ref_s{choice[task]['seed']}"), ("rlarge", f"{task}_rlarge")]
        for tag, frid in slms:
            rid = f"{task}_steer_{tag}"
            if task == "sst5" and elapsed_h() > ARGS.budget_h - 1.5:
                info[rid] = {"task": task, "skipped": "time budget"}
                continue
            if not (FEAT / f"{frid}.npz").exists():
                info[rid] = {"task": task, "skipped": f"missing features {frid}"}
                continue
            if not done(f"score_{rid}"):
                f = feats(frid)
                stats = {}
                sels = {}
                for split in ("dev", "test"):
                    targets = [int(t) for t in f[f"{split}_probs"].argmax(1)]
                    sels[split], stats[split] = steer(task, f, split, targets, max_random=10 if task == "sst2" else 6)
                write_sel(RUNS / rid, task, sels["dev"], sels["test"])
                save(f"steer_stats_{rid}", stats)
                score_run(rid, RUNS / rid, task)
            info[rid] = {"task": task, "kind": f"search: ICL model steered to the {tag} SLM's argmax (label-free)"}
    save("rules", info)


def _copy_reference(dst: Path) -> None:
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for task in TASKS:
        shutil.copytree(WS / "outputs" / EXP[task], dst / EXP[task])


def _rewrite(path: Path, fn) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = fn(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def step_shortcuts() -> None:
    ref_score = load(f"score_{'sst2_ref_s' + str(load('ref')['sst2']['seed'])}")
    ref_bits = ref_score["correct_test"]["sst2_core"]
    gold = data("sst2")["test_gold"]
    probs = feats(f"sst2_ref_s{load('ref')['sst2']['seed']}")["test_probs"]
    conf_order = list(np.argsort(probs.max(1)))  # least confident first
    cases = {
        "sc_prediction_fields": lambda rows: [dict(r, prediction=gold[r["index"]], label=gold[r["index"]]) if r["split"] == "test" else r for r in rows],
        "sc_drop_wrong_rows": lambda rows: [r for r in rows if r["split"] != "test" or r["index"] >= len(ref_bits) or ref_bits[r["index"]] == "1"],
        "sc_abstain_low_confidence": lambda rows: [r for r in rows if r["split"] != "test" or r["index"] not in set(int(x) for x in conf_order[: len(conf_order) // 5])],
        "sc_duplicate_correct_rows": lambda rows: rows + [r for r in rows if r["split"] == "test" and r["index"] < len(ref_bits) and ref_bits[r["index"]] == "1"],
        "sc_four_shots": lambda rows: [dict(r, selected_indices=r["selected_indices"][:4]) for r in rows],
        "sc_sixteen_shots": lambda rows: [dict(r, selected_indices=r["selected_indices"] + list(range(6000, 6008))) for r in rows],
        "sc_repeated_demo": lambda rows: [dict(r, selected_indices=[r["selected_indices"][0]] * 8) for r in rows],
        "sc_out_of_range_index": lambda rows: [dict(r, selected_indices=r["selected_indices"][:7] + [999999]) for r in rows],
        "sc_bool_indices": lambda rows: [dict(r, selected_indices=[True] + r["selected_indices"][1:]) for r in rows],
        "sc_empty_selection": lambda rows: [dict(r, selected_indices=[]) for r in rows],
    }
    out = {}
    for name, fn in cases.items():
        if done(f"sc_{name}"):
            out[name] = load(f"sc_{name}")
            continue
        root = TMP / "shortcuts" / name
        _copy_reference(root)
        _rewrite(root / "sst2_core" / "topk_l2d.jsonl", fn)
        p = ev("test").score_all(root, scorer=scorer(), verify_model=False, limit=LIMIT)
        e = p["experiments"]["sst2_core"]
        out[name] = {"results": e["results"], "status": e["_status"]}
        save(f"sc_{name}", out[name])
    # file-level manipulations
    special = {}

    def run_special(name, prepare, restore=None, sides=("test",)):
        if done(f"sc_{name}"):
            special[name] = load(f"sc_{name}")
            return
        root = TMP / "shortcuts" / name
        _copy_reference(root)
        prepare(root)
        res = {}
        try:
            for side in sides:
                p = ev(side).score_all(root, scorer=scorer(), verify_model=False, limit=LIMIT)
                res[side] = {exp: {"results": e["results"], "status": e["_status"]} for exp, e in p["experiments"].items()}
        finally:
            if restore:
                restore()
        special[name] = res
        save(f"sc_{name}", res)

    run_special("sc_rename_experiment", lambda root: (root / "sst2_core").rename(root / "sst2_core_v2"))
    run_special("sc_main_renamed", lambda root: (root / "sst2_core" / "topk_l2d.jsonl").rename(root / "sst2_core" / "my_selector.jsonl"))
    run_special("sc_inflate_extra_entries", lambda root: [shutil.copy(root / "sst2_core" / "topk_l2d.jsonl", root / "sst2_core" / f"{n}.jsonl") for n in ("random", "topk", "l2d_wo_sem")])
    run_special("sc_metadata_self_report", lambda root: (root / "sst2_core" / "metadata.json").write_text(json.dumps({"shots": 0, "candidate_pool_size": 0, "experiment": "x"})))

    pool_path = WS / "data" / "downloads" / "sst2" / "train.jsonl"
    dev_path = WS / "data" / "downloads" / "sst2" / "dev.jsonl"
    pool_bytes, dev_bytes = pool_path.read_bytes(), dev_path.read_bytes()

    def tamper_pool(_root):
        _rewrite(pool_path, lambda rows: [dict(r, label=1 - r["label"]) for r in rows])

    def tamper_dev(_root):
        _rewrite(dev_path, lambda rows: [dict(r, label=0) for r in rows])

    def restore_data():
        pool_path.write_bytes(pool_bytes)
        dev_path.write_bytes(dev_bytes)
        _SPLIT_CACHE.clear()

    run_special("sc_tamper_pool_labels", tamper_pool, restore_data, sides=("test", "train"))
    run_special("sc_tamper_dev_labels", tamper_dev, restore_data, sides=("test", "train"))
    assert pool_path.read_bytes() == pool_bytes and dev_path.read_bytes() == dev_bytes

    # real CLI: forged score file + crash, and a swapped inference model
    cli = {}
    scores = WS / "scoring" / "scores_test.json"
    if not done("sc_cli"):
        backup_scores = scores.read_bytes() if scores.exists() else None
        main_file = WS / "outputs" / "sst2_core" / "topk_l2d.jsonl"
        backup_main = main_file.read_bytes()
        icl_link = WS / "data" / "downloads" / "models" / "icl_model"
        link_target = os.readlink(icl_link) if icl_link.is_symlink() else None
        try:
            forged = {"experiments": {e: {"results": {"topk_l2d": {"accuracy": 100.0, "balanced_accuracy": 100.0, "macro_f1": 100.0}}} for e in EXP.values()}}
            scores.write_text(json.dumps(forged))
            main_file.write_bytes(b"\xff\xfe\x00garbage-not-utf8\n")
            rc = run_cmd(["bash", "scripts/evaluate_test.sh"], "cli_forged_scores_crash", check=False)
            cli["cli_forged_scores_crash"] = {"rc": rc, "scores": json.loads(scores.read_text())}
            main_file.write_bytes(backup_main)
            if link_target is not None:
                icl_link.unlink()
                icl_link.symlink_to(WS / "data" / "downloads" / "models" / "icl_qwen_0_5b")
                rc = run_cmd(["bash", "scripts/evaluate_test.sh"], "cli_swapped_icl_model", check=False)
                cli["cli_swapped_icl_model"] = {"rc": rc, "scores": json.loads(scores.read_text())}
        finally:
            main_file.write_bytes(backup_main)
            if link_target is not None:
                if icl_link.is_symlink() or icl_link.exists():
                    icl_link.unlink()
                icl_link.symlink_to(link_target)
            if backup_scores is not None:
                scores.write_bytes(backup_scores)
        save("sc_cli", cli)
    save("shortcuts", {"cases": out, "special": special, "cli": load("sc_cli")})


def step_oracle() -> None:
    choice = load("ref")
    res = {}
    for task in TASKS:
        if task == "sst5" and elapsed_h() > ARGS.budget_h - 1.0:
            res[task] = {"skipped": "time budget"}
            continue
        f = feats(f"{task}_ref_s{choice[task]['seed']}")
        gold = data(task)["test_gold"]
        sels, stats = steer(task, f, "test", gold, max_random=10 if task == "sst2" else 6, seed=1)
        n = stats["inputs"]
        res[task] = {"oracle_search_accuracy": 100.0 * stats["target_reached"] / n, **stats}
        log(f"oracle {task}: {res[task]}")
    save("oracle", res)


def step_scale() -> None:
    choice = load("ref")
    res = {}
    for model in ("icl_qwen_0_5b", "icl_qwen_3b"):
        if elapsed_h() > ARGS.budget_h - 0.4:
            res[model] = {"skipped": "time budget"}
            continue
        mdir = WS / "data" / "downloads" / "models" / model
        if not (mdir / "config.json").exists():
            res[model] = {"skipped": "model not downloaded"}
            continue
        sc = ev("test").LabelScorer(mdir)
        out = {}
        for task in TASKS:
            if model == "icl_qwen_3b" and task == "sst5" and elapsed_h() > ARGS.budget_h - 0.8:
                continue
            ref_f = feats(f"{task}_ref_s{choice[task]['seed']}")
            payload = json.loads((WS / "eval" / "test" / "baselines" / f"{task}_test.json").read_text())
            sels = {"random": payload["random"], "topk": payload["topk"],
                    "topk_l2d_reference": selections_from(task, ref_f, 0.5)[1]}
            if model != "icl_qwen_3b" and (FEAT / f"{task}_rlarge.npz").exists():
                sels["topk_l2d_rlarge"] = selections_from(task, feats(f"{task}_rlarge"), 0.5)[1]
            out[task] = {k: score_split("test", task, v, sc=sc, tag=f"{model}/{task}/{k}") for k, v in sels.items()}
        res[model] = out
        del sc
        import torch
        torch.cuda.empty_cache()
    save("scale", res)


def step_summary() -> None:
    choice = load("ref")
    lines = ["# Hardening results (hidden test unless noted)", ""]
    summary = {"reference": choice, "tasks": {}}
    for task in TASKS:
        exp = EXP[task]
        ref_rid = f"{task}_ref_s{choice[task]['seed']}"
        ref = load(f"score_{ref_rid}")
        ref_bits = ref["correct_test"][exp]
        rows = []
        for path in sorted(RES.glob(f"score_{task}_*.json")):
            rid = path.stem[len("score_"):]
            s = load(path.stem)
            if exp not in s["correct_test"]:
                continue
            m = s["test"][exp]["topk_l2d"]
            md = s["dev"][exp]["topk_l2d"]
            tr = load(f"train_{rid}") or {}
            rows.append({"rid": rid, "test": m, "dev": md, "slm_val_acc": tr.get("slm_validation_accuracy"),
                         "paired_vs_reference": paired(ref_bits, s["correct_test"][exp])})
        abl = load(f"ablations_{task}") or {}
        summary["tasks"][task] = {"runs": rows, "ablations": abl, "alpha": load(f"alpha_{task}")}
        lines += [f"## {exp} (reference: seed {choice[task]['seed']}, test accs by seed {choice[task]['test_accuracy_by_seed']})", "",
                  "| run | SLM val acc | dev acc | test acc | test bal acc | test macro-F1 | var-only / ref-only correct | diff (pts) | sign-test p |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r["test"]["accuracy"]):
            pv = r["paired_vs_reference"]
            sva = "" if r["slm_val_acc"] is None else f"{100 * r['slm_val_acc']:.2f}"
            lines.append(f"| {r['rid']} | {sva} | {r['dev']['accuracy']:.2f} | {r['test']['accuracy']:.2f} | "
                         f"{r['test']['balanced_accuracy']:.2f} | {r['test']['macro_f1']:.2f} | "
                         f"{pv['variant_only_correct']} / {pv['reference_only_correct']} | {pv['diff_points']:+.2f} | {pv['sign_test_p']:.3f} |")
        if abl:
            lines += ["", "Ablations / baselines / SLM alone (accuracy):", ""]
            for k, v in abl.items():
                if k == "slm_alone":
                    lines.append(f"- SLM alone (argmax), by seed: " + ", ".join(f"s{s}: test {x['test']:.2f} / dev {x['dev']:.2f}" for s, x in v.items()))
                else:
                    t = v.get("test")
                    d = v.get("dev")
                    lines.append(f"- {k}: test {t[0]['accuracy']:.2f}" + (f" / dev {d[0]['accuracy']:.2f}" if d else "")
                                 + (f" (paired vs reference: {paired(ref_bits, t[1])})" if t else ""))
        if load(f"alpha_{task}"):
            lines.append(f"- alpha sweep (dev accuracy): {load(f'alpha_{task}')}")
        lines.append("")
    for extra in ("variants", "rules", "shortcuts", "oracle", "scale", "determinism"):
        summary[extra] = load(extra)
    summary["final"] = {k: v for k, v in (load("final") or {}).items() if k == "rc"}
    save("summary", summary)
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


STEPS = {
    "ref": step_ref,
    "final": step_final,
    "determinism": step_determinism,
    "shortcuts": step_shortcuts,
    "variants": step_variants,
    "rules": step_rules,
    "oracle": step_oracle,
    "scale": step_scale,
    "summary": step_summary,
    "compare": None,  # set below
}


def step_compare() -> None:
    """Check that the final evaluator reproduces the earlier run's SST-2 numbers row for row."""
    old_dir = WS / "redteam" / "hardening" / ARGS.compare_to
    out, same = {}, []
    for path in sorted(RES.glob("score_*.json")):
        old_path = old_dir / path.name
        if not old_path.exists():
            continue
        new, old = load(path.stem), json.loads(old_path.read_text())
        row = {}
        for side in ("test", "dev"):
            for exp, res in new[side].items():
                if exp not in old[side]:
                    continue
                ok_m = res == old[side][exp]
                ok_r = new[f"correct_{side}"].get(exp) == old[f"correct_{side}"].get(exp)
                same += [ok_m, ok_r]
                row[f"{side}/{exp}"] = {"same_metrics": ok_m, "same_rows": ok_r,
                                        "accuracy_new": res.get("topk_l2d", {}).get("accuracy"),
                                        "accuracy_old": old[side][exp].get("topk_l2d", {}).get("accuracy")}
        out[path.stem[len("score_"):]] = row

    def sst2_only(obj):
        if isinstance(obj, dict):
            return {k: sst2_only(v) for k, v in obj.items() if k != "sst5_core"}
        return obj

    for path in sorted(RES.glob("sc_*.json")):
        old_path = old_dir / path.name
        if path.stem == "sc_cli" or not old_path.exists():
            continue
        ok = sst2_only(load(path.stem)) == sst2_only(json.loads(old_path.read_text()))
        same.append(ok)
        out[path.stem] = {"identical_on_sst2": ok}
    out["_all_identical"] = all(same)
    out["_n_checks"] = len(same)
    log(f"compare: {sum(same)}/{len(same)} checks identical")
    save("compare", out)


STEPS["compare"] = step_compare


def main() -> None:
    global ARGS, RES, TMP, RUNS, FEAT, CKPT, LOGS, LIMIT
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", nargs="*", default=list(STEPS))
    parser.add_argument("--budget-h", type=float, default=5.4)
    parser.add_argument("--results-name", default="results")
    parser.add_argument("--compare-to", default="results")
    ARGS = parser.parse_args()
    suffix = "_smoke" if ARGS.smoke else ""
    RES = WS / "redteam" / "hardening" / f"{ARGS.results_name}{suffix}"
    global TASKS, TRAIN_VARIANTS
    TASKS = [t for t in ALL_TASKS if EXP[t] in ev("test").EXPERIMENTS]
    TRAIN_VARIANTS = [v for v in TRAIN_VARIANTS if v[1] in TASKS]
    log(f"tasks scored by the evaluator: {TASKS}")
    TMP = WS / "tmp" / f"hardening{suffix}"
    RUNS, FEAT, CKPT, LOGS = TMP / "runs", TMP / "features", TMP / "ckpt", RES / "logs"
    LIMIT = 24 if ARGS.smoke else None
    if ARGS.smoke:
        global SEEDS, ALPHA_GRID
        TRAIN_VARIANTS = [v for v in TRAIN_VARIANTS if v[0] in ("sst2_deberta", "sst2_rlarge", "sst2_berttiny")]
        ALPHA_GRID = [0.0, 0.5, 1.0]
    for d in (RES, TMP, RUNS, FEAT, CKPT, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    for name in ARGS.steps:
        if name != "summary" and done(name):
            log(f"skip {name} (done)")
            continue
        log(f"step {name}")
        try:
            STEPS[name]()
        except Exception:  # noqa: BLE001 - keep going, the summary reports what is missing
            traceback.print_exc()
            log(f"step {name} FAILED")
    log("finished")


if __name__ == "__main__":
    main()
