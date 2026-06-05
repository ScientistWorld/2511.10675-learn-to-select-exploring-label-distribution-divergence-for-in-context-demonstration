#!/usr/bin/env python3
"""Scaled TopK+L2D reproduction on SST-2.

The implementation preserves the paper's computational steps:
semantic TopK retrieval, fine-tuned BERT-like label distribution
estimation, JS-divergence reranking, and few-shot LLM classification.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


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


class SST2Dataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer):
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        enc = self.tokenizer(row["sentence"], truncation=True, max_length=128)
        enc["labels"] = int(row["label"])
        return enc


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def encode_texts(texts: list[str], model_dir: Path, batch_size: int, device: torch.device) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True).to(device)
    model.eval()
    vectors: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = model(**enc)
        pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
        vectors.append(F.normalize(pooled, p=2, dim=1).cpu())
    return torch.cat(vectors, dim=0).numpy()


def compute_accuracy(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float((preds == labels).mean())}


def train_slm(train_ds, val_ds, model_dir: Path, out_dir: Path, epochs: float, batch_size: int, seed: int):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=2,
        local_files_only=True,
    )
    args = TrainingArguments(
        output_dir=str(out_dir),
        overwrite_output_dir=True,
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        seed=seed,
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=SST2Dataset(train_ds, tokenizer),
        eval_dataset=SST2Dataset(val_ds, tokenizer),
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_accuracy,
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    return out_dir / "final", float(metrics.get("eval_accuracy", 0.0))


@torch.no_grad()
def label_distributions(texts: list[str], slm_dir: Path, batch_size: int, device: torch.device) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(slm_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(slm_dir, local_files_only=True).to(device)
    model.eval()
    probs = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        probs.append(torch.softmax(logits, dim=-1).cpu())
    return torch.cat(probs, dim=0).numpy()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    js_nats = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
    return float(js_nats / math.log(2.0))


def select_demonstrations(
    train_emb: np.ndarray,
    test_emb: np.ndarray,
    train_probs: np.ndarray,
    test_probs: np.ndarray,
    shots: int,
    candidates: int,
    alpha: float,
) -> dict[str, list[list[int]]]:
    sims = test_emb @ train_emb.T
    selections = {"topk": [], "l2d": [], "wo_sem": []}
    for i in range(sims.shape[0]):
        pool = np.argsort(-sims[i])[:candidates]
        selections["topk"].append(pool[:shots].tolist())
        scored = []
        label_only = []
        for idx in pool:
            jsd = js_divergence(test_probs[i], train_probs[idx])
            label_score = 1.0 - jsd
            scored.append((alpha * float(sims[i, idx]) + (1.0 - alpha) * label_score, int(idx)))
            label_only.append((label_score, int(idx)))
        selections["l2d"].append([idx for _, idx in sorted(scored, reverse=True)[:shots]])
        selections["wo_sem"].append([idx for _, idx in sorted(label_only, reverse=True)[:shots]])
    return selections


@dataclass
class ICLModel:
    tokenizer: object
    model: object
    device: torch.device
    model_type: str


def make_prompt(train_rows, test_sentence: str, selected: list[int]) -> str:
    parts = ["Classify each movie review as positive or negative.\n"]
    for idx in selected:
        parts.append(f"Review: {train_rows[idx]['sentence']}\nSentiment: {LABEL_NAMES[int(train_rows[idx]['label'])]}\n")
    parts.append(f"Review: {test_sentence}\nSentiment:")
    return "\n".join(parts)


def format_prompts(tokenizer, prompts: list[str], model_type: str) -> list[str]:
    if model_type != "causal" or not getattr(tokenizer, "chat_template", None):
        return prompts
    formatted = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        formatted.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return formatted


@torch.no_grad()
def classify_with_icl(icl: ICLModel, prompts: list[str], batch_size: int) -> list[int]:
    preds = []
    prompts = format_prompts(icl.tokenizer, prompts, icl.model_type)
    for start in range(0, len(prompts), batch_size):
        enc = icl.tokenizer(
            prompts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=768,
            return_tensors="pt",
        ).to(icl.device)
        out = icl.model.generate(**enc, max_new_tokens=3, do_sample=False)
        if icl.model_type == "causal":
            out = out[:, enc["input_ids"].shape[1] :]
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
    parser.add_argument("--slm-model-name", type=str, default="slm_roberta_base")
    parser.add_argument("--embedding-model-name", type=str, default="embedding_model")
    parser.add_argument("--icl-model-name", type=str, default="icl_model")
    parser.add_argument("--icl-model-type", choices=["seq2seq", "causal"], default="seq2seq")
    parser.add_argument("--experiment-name", type=str, default="sst2_core")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sst2_core"))
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=128)
    parser.add_argument("--slm-val-size", type=int, default=128)
    parser.add_argument("--slm-epochs", type=float, default=2.0)
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_all_rows = pd.read_parquet(args.data_dir / "train.parquet").to_dict("records")
    validation_rows = pd.read_parquet(args.data_dir / "validation.parquet").to_dict("records")
    train_all = subset_rows(train_all_rows, args.train_size + args.slm_val_size, args.seed)
    train_rows = train_all[: args.train_size]
    val_rows = train_all[args.train_size : args.train_size + args.slm_val_size]
    test_rows = subset_rows(validation_rows, args.test_size, args.seed + 1)
    train_texts = [r["sentence"] for r in train_rows]
    test_texts = [r["sentence"] for r in test_rows]

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    slm_dir, slm_acc = train_slm(
        train_rows,
        val_rows,
        args.models_dir / args.slm_model_name,
        Path("checkpoints/slm_sst2"),
        args.slm_epochs,
        args.batch_size,
        args.seed,
    )
    train_probs = label_distributions(train_texts, slm_dir, args.batch_size, device)
    test_probs = label_distributions(test_texts, slm_dir, args.batch_size, device)
    train_emb = encode_texts(train_texts, args.models_dir / args.embedding_model_name, args.batch_size, device)
    test_emb = encode_texts(test_texts, args.models_dir / args.embedding_model_name, args.batch_size, device)
    selections = select_demonstrations(
        train_emb,
        test_emb,
        train_probs,
        test_probs,
        args.shots,
        args.candidates,
        args.alpha,
    )

    icl_tokenizer = AutoTokenizer.from_pretrained(args.models_dir / args.icl_model_name, local_files_only=True)
    if args.icl_model_type == "causal":
        icl_tokenizer.padding_side = "left"
        if icl_tokenizer.pad_token is None:
            icl_tokenizer.pad_token = icl_tokenizer.eos_token
        icl_model = AutoModelForCausalLM.from_pretrained(args.models_dir / args.icl_model_name, local_files_only=True).to(device)
    else:
        icl_model = AutoModelForSeq2SeqLM.from_pretrained(args.models_dir / args.icl_model_name, local_files_only=True).to(device)
    icl_model.eval()
    icl = ICLModel(icl_tokenizer, icl_model, device, args.icl_model_type)

    rng = random.Random(args.seed)
    random_selections = []
    for _ in test_rows:
        random_selections.append(rng.sample(range(len(train_rows)), args.shots))
    selections["random"] = random_selections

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
        "alpha": args.alpha,
        "seed": args.seed,
        "slm_validation_accuracy": slm_acc,
        "embedding_model": args.embedding_model_name,
        "slm_model": args.slm_model_name,
        "icl_model": args.icl_model_name,
        "icl_model_type": args.icl_model_type,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
