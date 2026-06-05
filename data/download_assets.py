#!/usr/bin/env python3
"""Download the public data and open models used by this reproduction."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


ASSETS = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "embedding_gte_model": "Alibaba-NLP/gte-base-en-v1.5",
    "slm_model": "prajjwal1/bert-tiny",
    "slm_roberta_base": "FacebookAI/roberta-base",
    "icl_model": "google/flan-t5-small",
    "icl_qwen_0_5b": "Qwen/Qwen2.5-0.5B-Instruct",
}

CUSTOM_CODE_ASSETS = {
    "embedding_gte_model": "Alibaba-NLP/new-impl",
}

BASE_MODEL_ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.model",
    "*.py",
    "README.md",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
]

MODEL_WEIGHT_PATTERNS = {
    "embedding_model": ["model.safetensors"],
    "embedding_gte_model": ["model.safetensors"],
    "slm_model": ["pytorch_model.bin"],
    "slm_roberta_base": ["model.safetensors"],
    "icl_model": ["model.safetensors"],
    "icl_qwen_0_5b": ["model.safetensors"],
}

SST2_FILES = {
    "train": "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/sst2/train-00000-of-00001.parquet",
    "validation": "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/sst2/validation-00000-of-00001.parquet",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/downloads"))
    args = parser.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    dataset_dir = root / "glue_sst2"
    dataset_dir.mkdir(exist_ok=True)
    for split, url in SST2_FILES.items():
        out = dataset_dir / f"{split}.parquet"
        if not out.exists():
            subprocess.run(["curl", "-L", "--fail", url, "-o", str(out)], check=True)

    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    for name, repo_id in ASSETS.items():
        local_dir = models_dir / name
        if not local_dir.exists():
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
                local_dir_use_symlinks=False,
                allow_patterns=BASE_MODEL_ALLOW_PATTERNS + MODEL_WEIGHT_PATTERNS[name],
            )
        if name in CUSTOM_CODE_ASSETS:
            snapshot_download(
                repo_id=CUSTOM_CODE_ASSETS[name],
                local_dir=str(local_dir),
                local_dir_use_symlinks=False,
                allow_patterns=["*.py"],
            )
            config_path = local_dir / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            auto_map = config.get("auto_map", {})
            for key, value in list(auto_map.items()):
                if isinstance(value, str) and "--" in value:
                    auto_map[key] = value.split("--", 1)[1]
            config["auto_map"] = auto_map
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if name == "slm_model":
            config_path = local_dir / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if "model_type" not in config:
                config["model_type"] = "bert"
                config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
