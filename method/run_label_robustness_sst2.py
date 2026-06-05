#!/usr/bin/env python3
"""Evaluate selected demonstrations under original, reversed, and arbitrary labels.

This follows the paper's noisy-label robustness analysis while reusing the
selection artifacts produced by the TopK+L2D run. It does not rerun selection:
it changes only the labels displayed in the in-context demonstrations.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


METHOD_FILES = {
    "random": "random.jsonl",
    "topk": "topk.jsonl",
    "l2d": "l2d.jsonl",
    "wo_sem": "wo_sem.jsonl",
}


def subset_rows(rows: list[dict], size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    if size <= 0 or size >= len(shuffled):
        return shuffled
    return shuffled[:size]


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def label_word(label: int, mode: str) -> str:
    if mode == "original":
        return "positive" if label == 1 else "negative"
    if mode == "reverse":
        return "negative" if label == 1 else "positive"
    if mode == "arbitrary":
        return "foo" if label == 1 else "bar"
    raise ValueError(f"unsupported label mode: {mode}")


def make_prompt(train_rows: list[dict], test_sentence: str, selected: list[int], mode: str) -> str:
    if mode == "arbitrary":
        parts = ["Classify each movie review as foo or bar. Foo means positive sentiment; bar means negative sentiment.\n"]
        target_prefix = "Label:"
    else:
        parts = ["Classify each movie review as positive or negative.\n"]
        target_prefix = "Sentiment:"
    for idx in selected:
        demo_label = label_word(int(train_rows[idx]["label"]), mode)
        parts.append(f"Review: {train_rows[idx]['sentence']}\n{target_prefix} {demo_label}\n")
    parts.append(f"Review: {test_sentence}\n{target_prefix}")
    return "\n".join(parts)


@torch.no_grad()
def classify(tokenizer, model, prompts: list[str], mode: str, model_type: str, batch_size: int, device: torch.device) -> list[int]:
    preds = []
    if model_type == "causal" and getattr(tokenizer, "chat_template", None):
        prompts = [
            tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            for prompt in prompts
        ]
    for start in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=768,
            return_tensors="pt",
        ).to(device)
        out = model.generate(**enc, max_new_tokens=3, do_sample=False)
        if model_type == "causal":
            out = out[:, enc["input_ids"].shape[1] :]
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        for text in decoded:
            norm = text.strip().lower()
            if mode == "arbitrary":
                preds.append(1 if "foo" in norm and "bar" not in norm else 0)
            else:
                preds.append(1 if "positive" in norm and "negative" not in norm else 0)
    return preds


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/downloads/glue_sst2"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/downloads/models"))
    parser.add_argument("--selection-dir", type=Path, default=Path("outputs/sst2_core"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--label-modes", nargs="+", default=["original", "reverse", "arbitrary"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    metadata = json.loads((args.selection_dir / "metadata.json").read_text(encoding="utf-8"))
    train_all_rows = pd.read_parquet(args.data_dir / "train.parquet").to_dict("records")
    train_all = subset_rows(train_all_rows, int(metadata["train_size"]) + int(metadata.get("slm_val_size", 512)), int(metadata["seed"]))
    train_rows = train_all[: int(metadata["train_size"])]

    method_rows = {name: read_jsonl(args.selection_dir / filename) for name, filename in METHOD_FILES.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    icl_model_name = metadata.get("icl_model", "icl_model")
    model_type = metadata.get("icl_model_type", "seq2seq")
    tokenizer = AutoTokenizer.from_pretrained(args.models_dir / icl_model_name, local_files_only=True)
    if model_type == "causal":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.models_dir / icl_model_name, local_files_only=True).to(device)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.models_dir / icl_model_name, local_files_only=True).to(device)
    model.eval()

    for mode in args.label_modes:
        out_dir = args.output_root / f"sst2_labels_{mode}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mode_metadata = dict(metadata)
        mode_metadata["experiment"] = f"sst2_labels_{mode}"
        mode_metadata["label_mode"] = mode
        (out_dir / "metadata.json").write_text(json.dumps(mode_metadata, indent=2), encoding="utf-8")

        for method_name, rows in method_rows.items():
            prompts = [
                make_prompt(train_rows, row["sentence"], row["selected_indices"], mode)
                for row in rows
            ]
            preds = classify(tokenizer, model, prompts, mode, model_type, args.batch_size, device)
            out_rows = []
            for row, pred in zip(rows, preds):
                out_row = dict(row)
                out_row["prediction"] = int(pred)
                out_row["label_mode"] = mode
                out_rows.append(out_row)
            write_jsonl(out_dir / f"{method_name}.jsonl", out_rows)


if __name__ == "__main__":
    main()
