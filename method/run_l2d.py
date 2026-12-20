#!/usr/bin/env python3
"""Run TopK + L2D demonstration selection end to end for one task.

Writes, for every development and hidden-test input, the 8 selected pool
indices to outputs/<task>_core/topk_l2d.jsonl (the format the evaluators read).
Ablations from the paper (w/o Sem: alpha = 0; w/o L2D: alpha = 1) go to a
separate, unscored directory. The SLM and retriever outputs can be saved for
reuse with --features-out.

Example (the reference configuration):
    python method/run_l2d.py --task sst2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2d  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG before torch is imported)
import numpy as np  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(l2d.TASKS), default="sst2")
    parser.add_argument("--data-dir", type=Path, default=Path("data/downloads"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/downloads/models"))
    parser.add_argument("--slm-model-name", default="slm_roberta_base")
    parser.add_argument("--embedding-model-name", default="embedding_gte_model")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment", default=None, help="default: <task>_core")
    parser.add_argument("--method-name", default="topk_l2d")
    parser.add_argument("--ablation-dir", type=Path, default=None, help="default: <output-root>/<task>_ablations")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--features-out", type=Path, default=None)
    parser.add_argument("--slm-train-fraction", type=float, default=0.8)
    parser.add_argument("--slm-epochs", type=float, default=3.0)
    parser.add_argument("--slm-lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=13, help="seed of the 8:2 SLM train/validation split")
    parser.add_argument("--slm-seed", type=int, default=13, help="seed of SLM initialisation and data order")
    args = parser.parse_args()

    task = args.task
    experiment = args.experiment or f"{task}_core"
    data = l2d.load_task(args.data_dir, task)
    pool = data["train"]
    num_labels = l2d.TASKS[task]["num_labels"]

    # Stage 2a: fine-tune the SLM on the 8:2 split of the training set.
    train_idx, val_idx = l2d.split_train(len(pool), args.slm_train_fraction, args.split_seed)
    ckpt_dir = args.checkpoint_dir or Path("checkpoints") / f"slm_{task}_{args.slm_model_name}_s{args.slm_seed}"
    slm_dir, slm_val_acc = l2d.train_slm(
        args.models_dir / args.slm_model_name,
        [pool[i] for i in train_idx],
        [pool[i] for i in val_idx] or [pool[0]],
        num_labels,
        ckpt_dir,
        epochs=args.slm_epochs,
        lr=args.slm_lr,
        batch_size=args.batch_size,
        seed=args.slm_seed,
    )
    print(f"[{task}] SLM validation accuracy: {slm_val_acc:.4f}", flush=True)

    # Stage 2b: label distributions for the pool and every input.
    pool_texts = [r["text"] for r in pool]
    dev_texts = [r["text"] for r in data["dev"]]
    test_texts = [r["text"] for r in data["test"]]
    pool_probs = l2d.label_distributions(slm_dir, pool_texts)
    dev_probs = l2d.label_distributions(slm_dir, dev_texts)
    test_probs = l2d.label_distributions(slm_dir, test_texts)

    # Stage 1: semantic retrieval embeddings.
    encoder = args.models_dir / args.embedding_model_name
    pool_emb = l2d.embed(encoder, pool_texts)
    dev_emb = l2d.embed(encoder, dev_texts)
    test_emb = l2d.embed(encoder, test_texts)

    if args.features_out is not None:
        args.features_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.features_out, pool_probs=pool_probs, dev_probs=dev_probs, test_probs=test_probs,
                            pool_emb=pool_emb.astype(np.float32), dev_emb=dev_emb.astype(np.float32),
                            test_emb=test_emb.astype(np.float32), slm_val_acc=slm_val_acc)

    # Stage 3: hybrid rerank of the TopK candidates.
    def run(alpha: float) -> tuple[list, list]:
        dev_sel = l2d.select_l2d(dev_emb, pool_emb, dev_probs, pool_probs, args.shots, args.candidates, alpha)
        test_sel = l2d.select_l2d(test_emb, pool_emb, test_probs, pool_probs, args.shots, args.candidates, alpha)
        return dev_sel, test_sel

    out_dir = args.output_root / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    l2d.write_selections(out_dir / f"{args.method_name}.jsonl", *run(args.alpha))

    ablation_dir = args.ablation_dir or args.output_root / f"{task}_ablations"
    l2d.write_selections(ablation_dir / "l2d_wo_sem.jsonl", *run(0.0))     # paper Table 4: w/o Sem
    l2d.write_selections(ablation_dir / "topk_alpha1.jsonl", *run(1.0))    # paper Table 4: w/o L2D

    dev_labels = np.array([int(r["label"]) for r in data["dev"]])
    metadata = {
        "experiment": experiment,
        "task": task,
        "method": args.method_name,
        "pool_size": len(pool),
        "slm_train_size": len(train_idx),
        "slm_val_size": len(val_idx),
        "slm_model": args.slm_model_name,
        "slm_seed": args.slm_seed,
        "split_seed": args.split_seed,
        "slm_epochs": args.slm_epochs,
        "slm_lr": args.slm_lr,
        "slm_validation_accuracy": slm_val_acc,
        "slm_dev_accuracy": float((dev_probs.argmax(1) == dev_labels).mean()),
        "embedding_model": args.embedding_model_name,
        "shots": args.shots,
        "candidates": args.candidates,
        "alpha": args.alpha,
        "note": "diagnostic only; the evaluators read nothing from this file",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
