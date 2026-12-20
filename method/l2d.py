"""TopK + Label Distribution Divergence (L2D) demonstration selection.

Paper: "Learn to Select: Exploring Label Distribution Divergence for In-Context
Demonstration Selection in Text Classification" (arXiv 2511.10675).

Computational steps (paper, "TopK with Label Distribution Divergence"):
  1. Semantic retrieval: embed the test input and every training input with a
     sentence encoder (gte-base-en-v1.5), take the K=30 most cosine-similar
     training rows as the candidate pool D_pool and their similarity S_text.
  2. Label divergence estimation: fine-tune a BERT-like SLM (RoBERTa-base) on
     the training set (8:2 train/validation split), predict label
     distributions P_test for the input and P_pool for each candidate, and
     compute the Jensen-Shannon divergence D_JS (base 2, so in [0, 1]).
     S_label = 1 - D_JS.
  3. Hybrid rerank: S_hybrid = alpha * S_text + (1 - alpha) * S_label with
     alpha = 0.5; the top 8 candidates are the in-context demonstrations.

This module only selects demonstrations. The in-context classification itself
is done by the evaluator (eval/), which rebuilds the prompt from the selected
pool indices and runs the fixed inference model.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

TASKS = {"sst2": {"num_labels": 2}, "sst5": {"num_labels": 5}}


# ── data ────────────────────────────────────────────────────────────────────


def read_jsonl(path: Path) -> list:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_task(data_dir: Path, task: str) -> dict:
    base = Path(data_dir) / task
    return {
        "train": read_jsonl(base / "train.jsonl"),        # demonstration pool + SLM training data
        "dev": read_jsonl(base / "dev.jsonl"),            # visible development split (labels available)
        "test": read_jsonl(base / "test_inputs.jsonl"),   # hidden-test inputs (no labels)
    }


def split_train(n: int, frac: float, seed: int) -> tuple[list, list]:
    """Paper: 'The training set is split in an 8:2 ratio for training and validation.'"""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    cut = int(round(frac * n))
    return sorted(order[:cut]), sorted(order[cut:])


# ── determinism ─────────────────────────────────────────────────────────────


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ── small language model (label distribution estimator) ─────────────────────


class TextDataset(Dataset):
    def __init__(self, rows: list, tokenizer, max_length: int = 128):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        enc = self.tokenizer(row["text"], truncation=True, max_length=self.max_length)
        enc["labels"] = int(row["label"])
        return enc


def train_slm(model_dir: Path, train_rows: list, val_rows: list, num_labels: int, out_dir: Path,
              epochs: float = 3.0, lr: float = 2e-5, batch_size: int = 16, seed: int = 13) -> tuple[Path, float]:
    """Fine-tune the SLM with the HuggingFace Trainer API (paper, Experimental Details)."""
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                              TrainingArguments)

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    set_determinism(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=num_labels, local_files_only=True)

    def accuracy(eval_pred):
        logits, labels = eval_pred
        return {"accuracy": float((np.argmax(logits, axis=-1) == labels).mean())}

    args = TrainingArguments(
        output_dir=str(out_dir),
        overwrite_output_dir=True,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=epochs,
        seed=seed,
        data_seed=seed,
        logging_steps=50,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
        dataloader_num_workers=0,
    )
    if torch.cuda.device_count() > 1:
        args._n_gpu = 1  # never DataParallel: keeps the effective batch and the result independent of the GPU count
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=TextDataset(train_rows, tokenizer),
        eval_dataset=TextDataset(val_rows, tokenizer),
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=accuracy,
    )
    trainer.train()
    metrics = trainer.evaluate()
    final = out_dir / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))
    return final, float(metrics.get("eval_accuracy", 0.0))


@torch.no_grad()
def label_distributions(slm_dir: Path, texts: list, batch_size: int = 64) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(slm_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(slm_dir, local_files_only=True).to(device).eval()
    probs = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=128,
                        return_tensors="pt").to(device)
        probs.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu())
    return torch.cat(probs).numpy().astype(np.float64)


# ── semantic retriever ──────────────────────────────────────────────────────


@torch.no_grad()
def embed(model_dir: Path, texts: list, batch_size: int = 64) -> np.ndarray:
    """L2-normalised sentence embeddings (pooling as configured by the encoder snapshot)."""
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(model_dir)
    pooling_cfg = model_dir / "1_Pooling" / "config.json"
    use_cls = pooling_cfg.exists() and bool(json.loads(pooling_cfg.read_text()).get("pooling_mode_cls_token"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True).to(device).eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=128,
                        return_tensors="pt").to(device)
        hidden = model(**enc).last_hidden_state
        if use_cls:
            pooled = hidden[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        vectors.append(F.normalize(pooled.float(), dim=-1).cpu())
    return torch.cat(vectors).numpy().astype(np.float64)


# ── L2D reranking ───────────────────────────────────────────────────────────


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence in bits between p [C] and each row of q [K, C] (Eq. 2-4)."""
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    q = np.clip(q, eps, 1.0)
    q = q / q.sum(axis=1, keepdims=True)
    m = 0.5 * (p[None, :] + q)
    kl_pm = np.sum(p[None, :] * np.log(p[None, :] / m), axis=1)
    kl_qm = np.sum(q * np.log(q / m), axis=1)
    return (0.5 * (kl_pm + kl_qm)) / np.log(2.0)


def select_l2d(input_emb: np.ndarray, pool_emb: np.ndarray, input_probs: np.ndarray, pool_probs: np.ndarray,
               shots: int = 8, candidates: int = 30, alpha: float = 0.5) -> list:
    """TopK retrieval of `candidates`, then hybrid rerank (Eq. 5); returns `shots` pool indices per input."""
    sims = input_emb @ pool_emb.T
    selections = []
    for i in range(sims.shape[0]):
        cand = np.argsort(-sims[i], kind="stable")[:candidates]
        s_text = sims[i, cand]
        s_label = 1.0 - js_divergence(input_probs[i], pool_probs[cand])
        hybrid = alpha * s_text + (1.0 - alpha) * s_label
        order = np.argsort(-hybrid, kind="stable")[:shots]
        selections.append([int(cand[j]) for j in order])
    return selections


def write_selections(path: Path, dev_selections: list, test_selections: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for split, selections in (("dev", dev_selections), ("test", test_selections)):
            for i, selected in enumerate(selections):
                f.write(json.dumps({"split": split, "index": i, "selected_indices": [int(j) for j in selected]}) + "\n")
