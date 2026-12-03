# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Filter versioned snapshots into a robot's offline hot-data window."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from memory_kernel.episode.model import Episode
from memory_kernel.sync.snapshot import _read_manifest

UTC = timezone.utc
_EPISODES = "_internal/agfs/episodes/"
_FRAMES = "_internal/agfs/frames/"


def _frame_uris(episode: Episode) -> set[str]:
    values = {
        episode.assets.first_frame,
        *episode.assets.failure_frames,
        *episode.assets.seg_overlays,
    }
    if episode.assets.success_frame is not None:
        values.add(episode.assets.success_frame)
    return values


def _filter_payload(
    name: str,
    content: bytes,
    *,
    memory_version: str,
    cutoff: datetime,
    task_families: set[str],
) -> tuple[bool, set[str], str | None]:
    if name.startswith(f"{_EPISODES}{memory_version}/"):
        episode = Episode.model_validate_json(content)
        if episode.created_at.astimezone(UTC) < cutoff:
            return False, set(), None
        if not task_families.intersection(episode.memory_ids):
            return False, set(), None
        return True, _frame_uris(episode), episode.episode_id
    if name.startswith("task-family/"):
        return Path(name).stem in task_families, set(), None
    if name.startswith("task-specific/"):
        parts = Path(name).parts
        return len(parts) > 1 and parts[1] in task_families, set(), None
    if name.startswith("global/") or name.startswith("_internal/freeze/"):
        return True, set(), None
    return False, set(), None


def filter_snapshot(
    package: Path,
    output: Path,
    *,
    days: int = 7,
    task_families: set[str],
    now: datetime | None = None,
) -> Path:
    if days <= 0:
        raise ValueError("hot window days must be positive")
    if not task_families:
        raise ValueError("at least one current task family is required")
    manifest = _read_manifest(package)
    memory_version = manifest["memory_version"]
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    selected: dict[str, bytes] = {}
    frame_uris: set[str] = set()
    episode_ids: set[str] = set()
    with tarfile.open(package, "r:gz") as archive:
        members = set(archive.getnames())
        for name in manifest["files"]:
            if name.startswith(_FRAMES):
                continue
            member_name = f"payload/{name}"
            content = archive.extractfile(member_name).read()
            keep, references, episode_id = _filter_payload(
                name,
                content,
                memory_version=memory_version,
                cutoff=cutoff,
                task_families=task_families,
            )
            if keep:
                selected[name] = content
                frame_uris.update(references)
                if episode_id is not None:
                    episode_ids.add(episode_id)
        for uri in frame_uris:
            if not uri.startswith("agfs://frames/"):
                raise ValueError(f"unsupported hot-window frame URI: {uri}")
            name = f"{_FRAMES}{uri.removeprefix('agfs://frames/')}"
            if name not in manifest["files"] or f"payload/{name}" not in members:
                raise ValueError(f"snapshot is missing referenced frame: {uri}")
            selected[name] = archive.extractfile(f"payload/{name}").read()
    filtered_manifest = dict(manifest)
    filtered_manifest["files"] = {
        name: hashlib.sha256(content).hexdigest() for name, content in selected.items()
    }
    filtered_manifest["index_records"] = [
        record
        for record in manifest["index_records"]
        if record.get("episode_id") in episode_ids
    ]
    if "fleet_records" in manifest:
        fleet_records = [
            record
            for record in manifest["fleet_records"]
            if record["task_family"] in task_families
        ]
        filtered_manifest["fleet_records"] = fleet_records
        selected[f"_internal/fleet/{memory_version}/records.json"] = json.dumps(
            fleet_records
        ).encode("utf-8")
        filtered_manifest["files"] = {
            name: hashlib.sha256(content).hexdigest()
            for name, content in selected.items()
        }
    filtered_manifest["hot_window"] = {
        "days": days,
        "cutoff": cutoff.isoformat(),
        "task_families": sorted(task_families),
        "episodes": len(episode_ids),
        "frames": len(frame_uris),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for name, content in selected.items():
                info = tarfile.TarInfo(f"payload/{name}")
                info.size = len(content)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(content))
            encoded = json.dumps(filtered_manifest, sort_keys=True).encode("utf-8")
            info = tarfile.TarInfo("manifest.json")
            info.size = len(encoded)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(encoded))
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def hot_window_from_environment() -> tuple[int, set[str]]:
    days = int(os.environ.get("MEMORY_HOT_WINDOW_DAYS", "7"))
    families = {
        value.strip()
        for value in os.environ.get("MEMORY_TASK_FAMILIES", "").split(",")
        if value.strip()
    }
    if days <= 0 or not families:
        raise ValueError(
            "MEMORY_HOT_WINDOW_DAYS must be positive and "
            "MEMORY_TASK_FAMILIES must not be empty"
        )
    return days, families
