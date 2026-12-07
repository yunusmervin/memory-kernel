# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "prepare_model", REPO / "tools" / "prepare_model.py"
)
assert spec and spec.loader
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_support_files_use_modelscope_without_downloading_weights(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in prepare.SUPPORT_FILES:
        path = model_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("support", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"external-weight")
    calls = []

    def record_download(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(prepare, "_download", record_download)
    prepare.prepare_model(model_dir, tmp_path / "support")
    assert calls == []
    assert (model_dir / "model.safetensors").read_bytes() == b"external-weight"


def test_missing_support_files_use_modelscope_whitelist(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def download(model_dir, *, support_only, backend):
        calls.append((model_dir, support_only, backend))
        for name in prepare.SUPPORT_FILES:
            path = model_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("support", encoding="utf-8")
        (model_dir / "model.safetensors").write_bytes(b"weight")

    monkeypatch.setattr(prepare, "_download", download)
    prepare.prepare_model(tmp_path / "model", tmp_path / "support")
    assert len(calls) == 1
    assert calls[0][1] is True
    assert calls[0][2] == "modelscope"


def test_missing_weight_downloads_full_model(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def download(model_dir, *, support_only, backend):
        calls.append((support_only, backend))
        names = prepare.SUPPORT_FILES if support_only else (prepare.WEIGHT_NAME,)
        for name in names:
            path = model_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"model-file")

    monkeypatch.setattr(prepare, "_download", download)
    prepare.prepare_model(tmp_path / "model", tmp_path / "support")
    assert calls == [(True, "modelscope"), (False, "modelscope")]


def test_download_failure_falls_back_to_bundled_support(tmp_path: Path, monkeypatch) -> None:
    support = tmp_path / "support"
    for name in prepare.SUPPORT_FILES:
        path = support / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"external-weight")

    def fail(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(prepare, "_download", fail)
    prepare.prepare_model(model, support)
    for name in prepare.SUPPORT_FILES:
        assert (model / name).read_text(encoding="utf-8") == name
    assert (model / "model.safetensors").read_bytes() == b"external-weight"


def test_incomplete_support_download_falls_back_to_bundled_support(
    tmp_path: Path, monkeypatch
) -> None:
    support = tmp_path / "support"
    for name in prepare.SUPPORT_FILES:
        path = support / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"external-weight")

    monkeypatch.setattr(prepare, "_download", lambda *args, **kwargs: None)
    prepare.prepare_model(model, support)
    for name in prepare.SUPPORT_FILES:
        assert (model / name).read_text(encoding="utf-8") == name


def test_incomplete_full_download_requires_model_weight(tmp_path: Path, monkeypatch) -> None:
    support = tmp_path / "support"
    for name in prepare.SUPPORT_FILES:
        path = support / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")

    monkeypatch.setattr(prepare, "_download", lambda *args, **kwargs: None)
    with pytest.raises(FileNotFoundError, match="full-model download did not provide"):
        prepare.prepare_model(tmp_path / "model", support)


def test_model_dir_must_not_be_a_file(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weight")
    with pytest.raises(ValueError, match="must be a directory"):
        prepare.prepare_model(path, tmp_path / "support")
