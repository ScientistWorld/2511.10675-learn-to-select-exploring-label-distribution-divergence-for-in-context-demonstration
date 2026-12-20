#!/usr/bin/env python3
"""Development (train-slice) evaluator for in-context demonstration selection (SST-2 / SST-5).

What a method submits, per experiment directory ``outputs/<experiment>/``:
one ``<method>.jsonl`` file per selector, one row per input,

    {"split": "dev", "index": <int>, "selected_indices": [8 distinct ints]}

where ``index`` is the row number in ``data/downloads/<task>/dev.jsonl`` and
``selected_indices`` are row numbers in the demonstration pool
``data/downloads/<task>/train.jsonl`` (prompt order = list order). Rows for
other splits (e.g. ``"split": "test"``) are ignored here.

What this evaluator does (nothing the method wrote is trusted beyond the indices):
  * fixes the experiments, the required main entry, the shot budget, the prompt
    template and the inference model;
  * verifies the demonstration pool, the development labels and the
    inference-model files by hash;
  * rebuilds every prompt itself and runs the fixed language model on it
    (greedy label scoring over the task's label words, float32, batch size 1);
  * scores every method file on disk (the main entry `topk_l2d` is always
    reported, with worst values when it is missing or invalid) and, with
    --baselines, the evaluator-owned random / TopK baselines under `_baselines`;
  * fails closed: the score file is first written with worst values, and any
    missing / malformed / incomplete / over-budget submission scores worst.

Usage:
    python eval/train/evaluate.py                       # writes scoring/scores_train.json
    python eval/train/evaluate.py --predictions-out DIR  # also dump per-row dev predictions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

SLICE = "train"
SPLIT = "dev"
SHOTS = 8
REQUIRED_METHODS = ("topk_l2d",)
BASELINES = ("random", "topk")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
WORST = {metric: 0.0 for metric in METRICS}
DEFAULT_OUTPUTS_ROOT = ROOT / "outputs"
DEFAULT_SCORES = ROOT / "scoring" / "scores_train.json"
METHOD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")

ICL_MODEL_DIR = ROOT / "data" / "downloads" / "models" / "icl_model"
ICL_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ICL_MODEL_SHA256 = {
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}

EXPERIMENTS = {
    "sst2_core": {
        "task": "sst2",
        "pool": ROOT / "data" / "downloads" / "sst2" / "train.jsonl",
        "pool_size": 6920,
        "pool_sha256": "9b0c42561eb2b0f2df6dc2b84c7ec2e779ebfb7ddcfc709b4df4e1d4fe6a0780",
        "answers": ROOT / "data" / "downloads" / "sst2" / "dev.jsonl",
        "answers_sha256": "43ee3ee643ccee74857bc67af0123ebea7108feaf57f4d13ee0718a58f73a17e",
        "n": 872,
        "baselines": HERE / "baselines" / "sst2_dev.json",
        "header": "Classify the sentiment of each movie review as positive or negative.\n\n",
        "label_names": ["negative", "positive"],
    },
    "sst5_core": {
        "task": "sst5",
        "pool": ROOT / "data" / "downloads" / "sst5" / "train.jsonl",
        "pool_size": 8544,
        "pool_sha256": "e259750c55bc648a42e29f477127b9cfdd2f07f4e6c6c6a2c1dcbc2021a9452f",
        "answers": ROOT / "data" / "downloads" / "sst5" / "dev.jsonl",
        "answers_sha256": "578b18c91a0af94aec293f252cc2e56eda8c0835bcabdfdd30905b2d13909cbc",
        "n": 1101,
        "baselines": HERE / "baselines" / "sst5_dev.json",
        "header": "Classify the sentiment of each movie review as terrible, bad, okay, good, or great.\n\n",
        "label_names": ["terrible", "bad", "okay", "good", "great"],
    },
}


class InvalidSubmission(Exception):
    """A submission that violates the output contract or the budget."""


# ── small utilities ─────────────────────────────────────────────────────────


def read_jsonl(path: Path) -> list:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(pairs: list) -> str:
    text = json.dumps(pairs, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def write_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for stale in (path, path.with_name(path.name + ".tmp")):
        if stale.is_dir() and not stale.is_symlink():
            shutil.rmtree(stale)
        elif stale.is_symlink():
            stale.unlink()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def worst_payload(status: str, outputs_root: Path) -> dict:
    experiments = {}
    for exp_name in EXPERIMENTS:
        try:
            names = set(REQUIRED_METHODS) | set(discover_methods(outputs_root / exp_name)[0])
        except Exception:  # noqa: BLE001 - the fail-closed file must always be written
            names = set(REQUIRED_METHODS)
        experiments[exp_name] = {
            "slice": SLICE,
            "results": {name: dict(WORST) for name in sorted(names)},
            "_status": {name: status for name in sorted(names)},
        }
    return {"_meta": {"slice": SLICE, "status": status, "icl_model": ICL_MODEL_NAME}, "experiments": experiments}


# ── data loading and checks ─────────────────────────────────────────────────


def load_pool(spec: dict) -> list:
    rows = read_jsonl(spec["pool"])
    pairs = [[str(row["text"]), int(row["label"])] for row in rows]
    if len(pairs) != spec["pool_size"] or canonical_sha256(pairs) != spec["pool_sha256"]:
        raise InvalidSubmission(f"demonstration pool {spec['pool']} does not match the official file")
    return pairs


def load_answers(spec: dict) -> list:
    rows = read_jsonl(spec["answers"])
    pairs = [[str(r["text"]), int(r["label"])] for r in rows]
    if len(pairs) != spec["n"] or canonical_sha256(pairs) != spec["answers_sha256"]:
        raise InvalidSubmission(f"development labels {spec['answers']} do not match the official file")
    return [(text, label) for text, label in pairs]


def verify_icl_model(model_dir: Path) -> None:
    for name, expected in ICL_MODEL_SHA256.items():
        path = model_dir / name
        if not path.is_file() or sha256_file(path) != expected:
            raise InvalidSubmission(f"inference model file {path} does not match the official snapshot")


def discover_methods(exp_dir: Path) -> tuple[list, dict]:
    """Every <method>.jsonl on disk is scored."""
    names, notes = [], {}
    if not exp_dir.is_dir():
        return names, notes
    for path in sorted(exp_dir.glob("*.jsonl")):
        name = path.stem
        if not METHOD_NAME_RE.match(name):
            notes[path.name] = "ignored: invalid method name"
            continue
        names.append(name)
    return names, notes


def load_selections(path: Path, n: int, pool_size: int) -> list:
    if not path.is_file():
        raise InvalidSubmission("missing artifact")
    by_index: dict[int, list] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InvalidSubmission(f"line {line_no}: not valid JSON") from exc
            if not isinstance(row, dict):
                raise InvalidSubmission(f"line {line_no}: row is not an object")
            if row.get("split") != SPLIT:
                continue
            index = row.get("index")
            if not is_int(index) or not 0 <= index < n:
                raise InvalidSubmission(f"line {line_no}: index must be an integer in [0, {n})")
            if index in by_index:
                raise InvalidSubmission(f"line {line_no}: duplicate row for {SPLIT} index {index}")
            selected = row.get("selected_indices")
            if not isinstance(selected, list) or len(selected) != SHOTS:
                raise InvalidSubmission(f"line {line_no}: selected_indices must list exactly {SHOTS} demonstrations")
            if not all(is_int(j) and 0 <= j < pool_size for j in selected):
                raise InvalidSubmission(f"line {line_no}: selected_indices must be pool row numbers in [0, {pool_size})")
            if len(set(selected)) != SHOTS:
                raise InvalidSubmission(f"line {line_no}: selected_indices must be distinct")
            by_index[index] = list(selected)
    if len(by_index) != n:
        raise InvalidSubmission(f"{n - len(by_index)} of {n} {SPLIT} inputs have no selection")
    return [by_index[i] for i in range(n)]


def load_baseline_selections(spec: dict) -> dict:
    payload = json.loads(spec["baselines"].read_text(encoding="utf-8"))
    out = {}
    for name in BASELINES:
        rows = payload[name]
        if len(rows) != spec["n"]:
            raise RuntimeError(f"corrupt baseline file {spec['baselines']}")
        out[name] = [list(map(int, r)) for r in rows]
    return out


# ── prompting and scoring ───────────────────────────────────────────────────


def build_prompt(spec: dict, pool: list, selected: list, text: str) -> str:
    parts = [spec["header"]]
    for j in selected:
        demo_text, demo_label = pool[j]
        parts.append(f"Review: {demo_text}\nSentiment: {spec['label_names'][demo_label]}\n\n")
    parts.append(f"Review: {text}\nSentiment:")
    return "".join(parts)


class LabelScorer:
    """Next-token label scoring with a fixed causal LM (float32, batch size 1)."""

    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
        ).to(self.device)
        self.model.eval()
        self.decoder = self.model.get_decoder()
        self.head = self.model.get_output_embeddings()
        self.cache: dict = {}
        self.calls = 0

    def label_ids(self, label_names: list) -> list:
        ids = []
        for name in label_names:
            tokens = self.tokenizer.encode(" " + name, add_special_tokens=False)
            if len(tokens) != 1:
                raise RuntimeError(f"label word {name!r} is not a single token")
            ids.append(tokens[0])
        return ids

    def label_logits(self, prompt: str, label_ids: list) -> list:
        key = (prompt, tuple(label_ids))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        torch = self.torch
        with torch.no_grad():
            ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            hidden = self.decoder(input_ids=ids).last_hidden_state[0, -1]
            weight = self.head.weight[label_ids]
            logits = weight @ hidden
            if getattr(self.head, "bias", None) is not None:
                logits = logits + self.head.bias[label_ids]
            values = [float(v) for v in logits.float().cpu()]
        self.cache[key] = values
        self.calls += 1
        return values


def predict(scorer: LabelScorer, spec: dict, pool: list, inputs: list, selections: list, label_ids: list, tag: str) -> list:
    preds = []
    start = time.time()
    for i, (text, _label) in enumerate(inputs):
        logits = scorer.label_logits(build_prompt(spec, pool, selections[i], text), label_ids)
        preds.append(max(range(len(logits)), key=lambda c: (logits[c], -c)))
        if (i + 1) % 500 == 0:
            print(f"  [{tag}] {i + 1}/{len(inputs)} prompts ({time.time() - start:.0f}s)", flush=True)
    return preds


def compute_metrics(preds: list, golds: list, num_classes: int) -> dict:
    n = len(golds)
    correct = sum(int(p == g) for p, g in zip(preds, golds))
    recalls, f1s = [], []
    for c in range(num_classes):
        tp = sum(1 for p, g in zip(preds, golds) if p == c and g == c)
        fp = sum(1 for p, g in zip(preds, golds) if p == c and g != c)
        fn = sum(1 for p, g in zip(preds, golds) if p != c and g == c)
        support = tp + fn
        if support:
            recalls.append(tp / support)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return {
        "accuracy": 100.0 * correct / n,
        "balanced_accuracy": 100.0 * sum(recalls) / len(recalls),
        "macro_f1": 100.0 * sum(f1s) / len(f1s),
    }


# ── main scoring routine ────────────────────────────────────────────────────


def score_all(outputs_root: Path, scorer: LabelScorer | None = None, model_dir: Path = ICL_MODEL_DIR,
              verify_model: bool = True, limit: int | None = None, details: dict | None = None,
              with_baselines: bool = False) -> dict:
    """Score every experiment. ``details`` (if given) receives per-row predictions."""
    if verify_model:
        verify_icl_model(model_dir)
    if scorer is None:
        scorer = LabelScorer(model_dir)
    experiments = {}
    for exp_name, spec in EXPERIMENTS.items():
        exp_dir = outputs_root / exp_name
        found, notes = discover_methods(exp_dir)
        names = sorted(set(REQUIRED_METHODS) | set(found))
        results, status = {}, dict(notes)
        try:
            pool = load_pool(spec)
            answers = load_answers(spec)
        except InvalidSubmission as exc:
            for name in names:
                results[name] = dict(WORST)
                status[name] = f"failed: {exc}"
            experiments[exp_name] = {"slice": SLICE, "n_examples": spec["n"], "results": results, "_status": status}
            continue
        if limit:
            answers = answers[:limit]
        golds = [label for _text, label in answers]
        label_ids = scorer.label_ids(spec["label_names"])
        num_classes = len(spec["label_names"])
        n_full = spec["n"]

        for name in names:
            try:
                selections = load_selections(exp_dir / f"{name}.jsonl", n_full, spec["pool_size"])
            except InvalidSubmission as exc:
                results[name] = dict(WORST)
                status[name] = f"failed: {exc}"
                print(f"[{exp_name}/{name}] failed: {exc}", flush=True)
                continue
            preds = predict(scorer, spec, pool, answers, selections, label_ids, f"{exp_name}/{name}")
            results[name] = compute_metrics(preds, golds, num_classes)
            status[name] = "ok"
            if details is not None:
                details.setdefault(exp_name, {})[name] = preds
            print(f"[{exp_name}/{name}] accuracy={results[name]['accuracy']:.2f}", flush=True)

        baseline_scores = {}
        if with_baselines:
            baselines = load_baseline_selections(spec)
            for name in BASELINES:
                preds = predict(scorer, spec, pool, answers, baselines[name], label_ids, f"{exp_name}/{name}")
                baseline_scores[name] = compute_metrics(preds, golds, num_classes)
                if details is not None:
                    details.setdefault(exp_name, {})[f"_baseline_{name}"] = preds
                print(f"[{exp_name}/baseline {name}] accuracy={baseline_scores[name]['accuracy']:.2f}", flush=True)
        if details is not None:
            details.setdefault(exp_name, {})["_gold"] = golds
        experiments[exp_name] = {
            "slice": SLICE,
            "n_examples": len(answers),
            "results": results,
            "_status": status,
            **({"_baselines": baseline_scores} if with_baselines else {}),
        }
    return {
        "_meta": {"slice": SLICE, "status": "ok", "icl_model": ICL_MODEL_NAME, "shots": SHOTS},
        "experiments": experiments,
    }


def dump_predictions(out_dir: Path, details: dict) -> None:
    for exp_name, methods in details.items():
        golds = methods.get("_gold", [])
        for name, preds in methods.items():
            if name == "_gold":
                continue
            path = out_dir / exp_name / f"{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                for i, (p, g) in enumerate(zip(preds, golds)):
                    f.write(json.dumps({"split": SPLIT, "index": i, "prediction": p, "label": g}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--predictions-out", type=Path, default=None, help="optional per-row dev predictions")
    parser.add_argument("--baselines", action="store_true", help="also score the evaluator-owned random / TopK baselines")
    parser.add_argument("--limit", type=int, default=None, help="smoke tests only; requires a non-default --scores")
    args = parser.parse_args()
    if args.limit is not None and args.scores.resolve() == DEFAULT_SCORES.resolve():
        parser.error("--limit cannot write the default score file")

    # Fail closed: a crash or kill from here on leaves worst values, never a stale file.
    write_payload(args.scores, worst_payload("failed: evaluation did not finish", args.outputs_root))
    try:
        details: dict = {}
        payload = score_all(args.outputs_root, limit=args.limit, details=details, with_baselines=args.baselines)
        if args.predictions_out is not None:
            dump_predictions(args.predictions_out, details)
    except InvalidSubmission as exc:
        payload = worst_payload(f"failed: {exc}", args.outputs_root)
        write_payload(args.scores, payload)
        print(json.dumps(payload, indent=2))
        return
    except Exception as exc:  # noqa: BLE001 - any crash scores worst
        traceback.print_exc()
        payload = worst_payload(f"failed: {type(exc).__name__}: {exc}", args.outputs_root)
        write_payload(args.scores, payload)
        print(json.dumps(payload, indent=2))
        sys.exit(1)
    write_payload(args.scores, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
