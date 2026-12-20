#!/usr/bin/env python3
"""Download the public data and open models used by this gym.

Data: the sentence-level SST-2 splits used by the paper (Table 1: 6,920 /
872 / 1,821), from the `SetFit/sst2` dataset repository on the HuggingFace Hub.

  data/downloads/<task>/train.jsonl        demonstration pool (text, label)
  data/downloads/<task>/dev.jsonl          visible development split (text, label)
  data/downloads/<task>/test_inputs.jsonl  hidden-test inputs, text only

The test labels are deliberately NOT written anywhere under data/: the
held-out answers live only in eval/test/.

Models: pinned HuggingFace snapshots (see MODELS below). Every fetch is
idempotent: an existing directory (or a symlink to a local cache) is kept.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import urllib.request
from pathlib import Path


DATASETS = {
    "sst2": "SetFit/sst2",
}
DATASET_REVISIONS = {
    "sst2": "00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0",
}

# name -> (repo, revision or None, weight patterns, core?). The core models are pinned to the
# revisions the reference was produced with (weights verified against the Hub LFS hashes).
MODELS = {
    # Fixed in-context inference model (hash-checked by eval/).
    "icl_model": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", ["model.safetensors"], True),
    # Paper's semantic retriever (custom code from Alibaba-NLP/new-impl).
    "embedding_gte_model": ("Alibaba-NLP/gte-base-en-v1.5", "892d11dc7320304e154eff120028c58cffd4e739", ["model.safetensors"], True),
    # Paper's default small language model for label distributions.
    "slm_roberta_base": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b", ["model.safetensors"], True),
    # Extra auxiliary models used by the hardening variants (paper Table 3 studies other SLMs).
    "slm_deberta_v3_base": ("microsoft/deberta-v3-base", None, ["pytorch_model.bin", "spm.model"], False),
    "slm_roberta_large": ("FacebookAI/roberta-large", None, ["model.safetensors"], False),
    "slm_bert_tiny": ("prajjwal1/bert-tiny", None, ["pytorch_model.bin"], False),
    # Other model scales of the inference-model family, used only for diagnostics.
    "icl_qwen_0_5b": ("Qwen/Qwen2.5-0.5B-Instruct", None, ["model.safetensors"], False),
    "icl_qwen_3b": ("Qwen/Qwen2.5-3B-Instruct", None, ["model*.safetensors", "model.safetensors.index.json"], False),
}

CUSTOM_CODE = {"embedding_gte_model": ("Alibaba-NLP/new-impl", "40ced75c3017eb27626c9d4ea981bde21a2662f4")}

BASE_PATTERNS = [
    "*.json",
    "*.txt",
    "*.model",
    "*.py",
    "README.md",
]


def fetch(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-s", "-S", url, "-o", str(out)], check=True)


def snapshot_download(repo_id: str, local_dir: str, allow_patterns: list[str], revision: str | None = None) -> None:
    """Minimal curl-based replacement for huggingface_hub.snapshot_download."""
    rev = revision or "main"
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo_id}/revision/{rev}", timeout=60) as resp:
        info = json.load(resp)
    files = [s["rfilename"] for s in info.get("siblings", [])]
    wanted = [f for f in files if any(fnmatch.fnmatch(f, pat) for pat in allow_patterns)]
    for rel in wanted:
        out = Path(local_dir) / rel
        if out.exists():
            continue
        tmp = out.with_name(out.name + ".part")
        fetch(f"https://huggingface.co/{repo_id}/resolve/{info.get('sha', rev)}/{rel}", tmp)
        tmp.rename(out)


def download_dataset(task: str, repo: str, root: Path) -> None:
    out_dir = root / task
    out_dir.mkdir(parents=True, exist_ok=True)
    rev = DATASET_REVISIONS[task]
    base = f"https://huggingface.co/datasets/{repo}/resolve/{rev}"
    targets = {"train": out_dir / "train.jsonl", "dev": out_dir / "dev.jsonl"}
    for split, path in targets.items():
        if path.exists():
            continue
        raw = out_dir / f".{split}.raw.jsonl"
        fetch(f"{base}/{split}.jsonl", raw)
        with raw.open(encoding="utf-8") as fin, path.open("w", encoding="utf-8") as fout:
            for line in fin:
                if line.strip():
                    row = json.loads(line)
                    fout.write(json.dumps({"text": row["text"], "label": int(row["label"])}) + "\n")
        raw.unlink()
    test_inputs = out_dir / "test_inputs.jsonl"
    if not test_inputs.exists():
        raw = out_dir / ".test.raw.jsonl"
        fetch(f"{base}/test.jsonl", raw)
        with raw.open(encoding="utf-8") as fin, test_inputs.open("w", encoding="utf-8") as fout:
            for index, line in enumerate(l for l in fin if l.strip()):
                row = json.loads(line)
                # Inputs only: the answers are kept out of data/.
                fout.write(json.dumps({"index": index, "text": row["text"]}) + "\n")
        raw.unlink()


def download_model(name: str, repo: str, revision: str | None, weights: list[str], models_dir: Path) -> None:
    local_dir = models_dir / name
    if local_dir.exists() and (local_dir / "config.json").exists():
        return
    snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=BASE_PATTERNS + weights,
    )
    if name in CUSTOM_CODE:
        code_repo, code_rev = CUSTOM_CODE[name]
        snapshot_download(repo_id=code_repo, revision=code_rev, local_dir=str(local_dir), allow_patterns=["*.py"])
        config_path = local_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        auto_map = config.get("auto_map", {})
        for key, value in list(auto_map.items()):
            if isinstance(value, str) and "--" in value:
                auto_map[key] = value.split("--", 1)[1]
        config["auto_map"] = auto_map
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if name == "slm_bert_tiny":
        config_path = local_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if "model_type" not in config:
            config["model_type"] = "bert"
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/downloads"))
    parser.add_argument("--core-only", action="store_true", help="skip the extra models used only by hardening variants")
    args = parser.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for task, repo in DATASETS.items():
        download_dataset(task, repo, root)

    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    for name, (repo, revision, weights, core) in MODELS.items():
        if args.core_only and not core:
            continue
        download_model(name, repo, revision, weights, models_dir)


if __name__ == "__main__":
    main()
