#!/usr/bin/env python3
"""Random and semantic TopK baselines for the SST-2 ICL benchmark."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer


LABEL_NAMES = {0: "negative", 1: "positive"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subset_rows(rows: list[dict], size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    if size <= 0 or size >= len(shuffled):
        return shuffled
    return shuffled[:size]


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def encode_texts(texts: list[str], model_dir: Path, batch_size: int, device: torch.device) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device)
    model.eval()
    vectors: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = model(**enc)
        pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
        vectors.append(F.normalize(pooled, p=2, dim=1).cpu())
    return torch.cat(vectors, dim=0).numpy()


def select_baselines(train_emb: np.ndarray, test_emb: np.ndarray, shots: int, seed: int) -> dict[str, list[list[int]]]:
    sims = test_emb @ train_emb.T
    topk = [np.argsort(-sims[i])[:shots].tolist() for i in range(sims.shape[0])]
    rng = random.Random(seed)
    random_selections = [rng.sample(range(train_emb.shape[0]), shots) for _ in range(sims.shape[0])]
    return {"random": random_selections, "topk": topk}


@dataclass
class ICLModel:
    tokenizer: object
    model: object
    device: torch.device


def make_prompt(train_rows: list[dict], test_sentence: str, selected: list[int]) -> str:
    parts = ["Classify each movie review as positive or negative.\n"]
    for idx in selected:
        label = LABEL_NAMES[int(train_rows[idx]["label"])]
        parts.append(f"Review: {train_rows[idx]['sentence']}\nSentiment: {label}\n")
    parts.append(f"Review: {test_sentence}\nSentiment:")
    return "\n".join(parts)


@torch.no_grad()
def classify_with_icl(icl: ICLModel, prompts: list[str], batch_size: int) -> list[int]:
    preds = []
    for start in range(0, len(prompts), batch_size):
        enc = icl.tokenizer(
            prompts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=768,
            return_tensors="pt",
        ).to(icl.device)
        out = icl.model.generate(**enc, max_new_tokens=3, do_sample=False)
        decoded = icl.tokenizer.batch_decode(out, skip_special_tokens=True)
        for text in decoded:
            norm = text.strip().lower()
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
    parser.add_argument("--experiment-name", type=str, default="sst2_core")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sst2_baselines"))
    parser.add_argument("--train-size", type=int, default=2048)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--slm-val-size", type=int, default=512)
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--slm-validation-accuracy", type=float, default=0.0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_all_rows = pd.read_parquet(args.data_dir / "train.parquet").to_dict("records")
    validation_rows = pd.read_parquet(args.data_dir / "validation.parquet").to_dict("records")
    train_all = subset_rows(train_all_rows, args.train_size + args.slm_val_size, args.seed)
    train_rows = train_all[: args.train_size]
    test_rows = subset_rows(validation_rows, args.test_size, args.seed + 1)

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_texts = [r["sentence"] for r in train_rows]
    test_texts = [r["sentence"] for r in test_rows]
    train_emb = encode_texts(train_texts, args.models_dir / "embedding_model", args.batch_size, device)
    test_emb = encode_texts(test_texts, args.models_dir / "embedding_model", args.batch_size, device)
    selections = select_baselines(train_emb, test_emb, args.shots, args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.models_dir / "icl_model", local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.models_dir / "icl_model", local_files_only=True).to(device)
    model.eval()
    icl = ICLModel(tokenizer, model, device)

    for method_name, selected_lists in selections.items():
        prompts = [make_prompt(train_rows, row["sentence"], selected_lists[i]) for i, row in enumerate(test_rows)]
        preds = classify_with_icl(icl, prompts, args.batch_size)
        rows = []
        for i, row in enumerate(test_rows):
            rows.append(
                {
                    "id": i,
                    "sentence": row["sentence"],
                    "label": int(row["label"]),
                    "prediction": int(preds[i]),
                    "selected_indices": selected_lists[i],
                }
            )
        write_jsonl(args.output_dir / f"{method_name}.jsonl", rows)

    metadata = {
        "experiment": args.experiment_name,
        "dataset": "glue/sst2 validation",
        "train_size": args.train_size,
        "test_size": args.test_size,
        "slm_val_size": args.slm_val_size,
        "shots": args.shots,
        "candidate_pool_size": args.candidates,
        "seed": args.seed,
        "slm_validation_accuracy": args.slm_validation_accuracy,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "icl_model": "google/flan-t5-small",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
