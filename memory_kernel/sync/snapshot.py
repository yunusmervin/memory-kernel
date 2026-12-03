# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Versioned canonical and index snapshots with atomic application."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymilvus import MilvusClient

from memory_kernel.episode.milvus_sink import episode_collection_name

UTC = timezone.utc
_PLACEHOLDER = "{{MEMORY_ROOT}}"
_EXCLUDED = {".git", ".milvus", "outbox", "logs", "pids", "__pycache__"}


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _snapshot_files(memory_root: Path, memory_version: str) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(memory_root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(memory_root)
        if any(part in _EXCLUDED for part in relative.parts):
            continue
        if relative.parts[0] == "_internal" and "freeze" in relative.parts:
            if path.name not in {f"{memory_version}.manifest.json", "agfs-readonly.json"}:
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
            portable = _replace_root(value, memory_root, _PLACEHOLDER)
            files[relative.as_posix()] = (
                json.dumps(portable, sort_keys=True).encode("utf-8") + b"\n"
            )
        else:
            files[relative.as_posix()] = path.read_bytes()
    return files


def _replace_root(value: Any, root: Path, replacement: str) -> Any:
    if isinstance(value, dict):
        return {key: _replace_root(item, root, replacement) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_root(item, root, replacement) for item in value]
    if isinstance(value, str):
        return value.replace(str(root), replacement)
    return value


def publish_snapshot(
    memory_root: Path,
    *,
    memory_version: str,
    output: Path,
    milvus_uri: str | None = None,
    fleet_records: list[dict[str, Any]] | None = None,
) -> Path:
    memory_root = memory_root.resolve()
    robot = memory_root.name
    files = _snapshot_files(memory_root, memory_version)
    uri = milvus_uri or str(memory_root / ".milvus" / "episodes.db")
    client = MilvusClient(uri=uri)
    try:
        collection = episode_collection_name(memory_version)
        if client.has_collection(collection_name=collection):
            client.load_collection(collection_name=collection)
            records = client.query(
                collection_name=collection,
                filter=f'robot == "{robot}"',
                output_fields=["*"],
                limit=10000,
            )
        else:
            records = []
    finally:
        client.close()
    if fleet_records is not None:
        files[f"_internal/fleet/{memory_version}/records.json"] = json.dumps(
            fleet_records
        ).encode("utf-8")
    manifest = {
        "schema_version": 1,
        "robot": robot,
        "memory_version": memory_version,
        "created_at": datetime.now(UTC).isoformat(),
        "collection": episode_collection_name(memory_version),
        "files": {name: _sha256(content) for name, content in files.items()},
        "index_records": records,
        **({"fleet_records": fleet_records} if fleet_records is not None else {}),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for name, content in files.items():
                info = tarfile.TarInfo(f"payload/{name}")
                info.size = len(content)
                info.mode = 0o644
                with tempfile.TemporaryFile() as stream:
                    stream.write(content)
                    stream.seek(0)
                    archive.addfile(info, stream)
            encoded = json.dumps(manifest, sort_keys=True).encode("utf-8")
            info = tarfile.TarInfo("manifest.json")
            info.size = len(encoded)
            info.mode = 0o644
            with tempfile.TemporaryFile() as stream:
                stream.write(encoded)
                stream.seek(0)
                archive.addfile(info, stream)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _read_manifest(package: Path) -> dict[str, Any]:
    with tarfile.open(package, "r:gz") as archive:
        try:
            member = archive.getmember("manifest.json")
        except KeyError as exc:
            raise ValueError("snapshot manifest is missing") from exc
        manifest = json.load(archive.extractfile(member))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError("invalid snapshot manifest")
    if not isinstance(manifest.get("index_records"), list):
        raise ValueError("snapshot index records are missing")
    return manifest


def _extract_and_verify(
    package: Path, destination: Path, manifest: dict[str, Any], restore_root: Path
) -> None:
    destination.mkdir(parents=True)
    expected = manifest["files"]
    with tarfile.open(package, "r:gz") as archive:
        for name in expected:
            member_name = f"payload/{name}"
            try:
                member = archive.getmember(member_name)
            except KeyError as exc:
                raise ValueError(f"snapshot file is missing: {name}") from exc
            if not member.isfile():
                raise ValueError(f"invalid snapshot member: {name}")
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"snapshot path escapes payload: {name}")
            content = archive.extractfile(member).read()
            if _sha256(content) != expected[name]:
                raise ValueError(f"snapshot content hash mismatch: {name}")
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    if "fleet_records" in manifest:
        path = (
            destination
            / "_internal"
            / "fleet"
            / manifest["memory_version"]
            / "records.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest["fleet_records"]), encoding="utf-8")
    actual = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
    }
    if actual != set(expected):
        raise ValueError("snapshot file list differs from its manifest")
    for name in expected:
        if name.startswith("_internal/freeze/"):
            path = destination / name
            value = json.loads(path.read_text(encoding="utf-8"))
            restored = _replace_root(value, Path(_PLACEHOLDER), str(restore_root))
            path.write_text(json.dumps(restored, sort_keys=True) + "\n", encoding="utf-8")


def _atomic_exchange(current: Path, staged: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is not None:
        result = renameat2(
            -100,
            os.fsencode(current),
            -100,
            os.fsencode(staged),
            2,
        )
        if result == 0:
            return
        error = ctypes.get_errno()
        if error not in {2, 22, 38, 95}:
            raise OSError(error, os.strerror(error))
    previous = current.with_name(f".{current.name}.previous-{uuid.uuid4().hex}")
    os.rename(current, previous)
    try:
        os.rename(staged, current)
    except Exception:
        os.rename(previous, current)
        raise
    else:
        shutil.rmtree(previous)


def apply_snapshot(package: Path, memory_root: Path) -> Path:
    manifest = _read_manifest(package)
    memory_root = memory_root.resolve()
    if manifest.get("robot") != memory_root.name:
        raise ValueError("snapshot robot differs from the target memory root")
    memory_root.parent.mkdir(parents=True, exist_ok=True)
    staging = memory_root.with_name(f".{memory_root.name}.apply-{uuid.uuid4().hex}")
    try:
        _extract_and_verify(package, staging, manifest, memory_root)
        if memory_root.exists():
            _atomic_exchange(memory_root, staging)
        else:
            os.rename(staging, memory_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return memory_root
