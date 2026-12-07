# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Prepare Qwen embedding model files without coupling deployment to one host."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

REPO_ID = "Qwen/Qwen3-VL-Embedding-2B"
WEIGHT_NAME = "model.safetensors"
SUPPORT_FILES = (
    "1_Pooling/config.json",
    "added_tokens.json",
    "chat_template.jinja",
    "config.json",
    "config_sentence_transformers.json",
    "merges.txt",
    "modules.json",
    "preprocessor_config.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "scripts/qwen3_vl_embedding.py",
)


def _download(repo_dir: Path, *, support_only: bool, backend: str) -> None:
    if backend == "modelscope":
        from modelscope import snapshot_download

        snapshot_download(
            REPO_ID,
            local_dir=str(repo_dir),
            allow_patterns=list(SUPPORT_FILES) if support_only else None,
        )
    elif backend == "huggingface":
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPO_ID,
            local_dir=str(repo_dir),
            allow_patterns=list(SUPPORT_FILES) if support_only else None,
        )
    else:
        raise ValueError(f"unsupported model download backend: {backend}")


def _copy_support_files(support_dir: Path, model_dir: Path) -> None:
    for name in SUPPORT_FILES:
        source = support_dir / name
        destination = model_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"model support file is missing: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)


def prepare_model(model_dir: Path, support_dir: Path) -> None:
    if model_dir.exists() and not model_dir.is_dir():
        raise ValueError("QWEN_MODEL_DIR must be a directory, not a file")
    backend = os.environ.get("MODEL_DOWNLOAD_BACKEND", "modelscope")
    model_dir.mkdir(parents=True, exist_ok=True)
    missing_support = [name for name in SUPPORT_FILES if not (model_dir / name).is_file()]
    if missing_support:
        try:
            _download(model_dir, support_only=True, backend=backend)
            missing_support = [
                name for name in SUPPORT_FILES if not (model_dir / name).is_file()
            ]
            if missing_support:
                raise FileNotFoundError(
                    "support-file download did not provide: " + ", ".join(missing_support)
                )
        except Exception as exc:
            print(
                f"{backend} support-file download failed; using bundled files: {exc}",
                file=sys.stderr,
            )
            _copy_support_files(support_dir, model_dir)
    if not (model_dir / WEIGHT_NAME).is_file():
        _download(model_dir, support_only=False, backend=backend)
        if not (model_dir / WEIGHT_NAME).is_file():
            raise FileNotFoundError(
                f"{backend} full-model download did not provide: {model_dir / WEIGHT_NAME}"
            )


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_model.py MODEL_DIR SUPPORT_DIR")
    model_dir = Path(sys.argv[1]).expanduser().resolve()
    support_dir = Path(sys.argv[2]).expanduser().resolve()
    prepare_model(model_dir, support_dir)
    print(f"Qwen model files ready: {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
