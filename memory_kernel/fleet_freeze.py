# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Combined robot-partition and fleet freeze manifests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pymilvus import MilvusClient

from memory_kernel.memory.freeze import _row_digest, check_freeze, freeze_memory_version
from memory_kernel.promotion import fleet_collection_name

UTC = timezone.utc


def _fleet_rows(client: MilvusClient, collection: str, fleet_id: str) -> list[dict]:
    client.load_collection(collection_name=collection)
    return client.query(
        collection_name=collection,
        filter=f'fleet_id == "{fleet_id}"',
        output_fields=["*"],
        limit=10000,
    )


def freeze_fleet_version(
    memory_dir: Path,
    *,
    memory_version: str,
    fleet_id: str,
    memory_repo: str | None = None,
) -> Path:
    robots = [
        path.name
        for path in sorted(memory_dir.iterdir())
        if path.is_dir()
        and path.name != "fleet"
        and (path / "_internal" / "agfs" / "episodes" / memory_version).is_dir()
    ]
    if not robots:
        raise ValueError("fleet freeze requires at least one robot partition")
    manifests = {
        robot: str(
            freeze_memory_version(
                robot=robot,
                version=memory_version,
                memory_dir=memory_dir,
                memory_repo=memory_repo,
            )
        )
        for robot in robots
    }
    uri = str(memory_dir / "fleet" / ".milvus" / "fleet.db")
    collection = fleet_collection_name(memory_version)
    client = MilvusClient(uri=uri)
    try:
        if not client.has_collection(collection_name=collection):
            raise ValueError(f"fleet collection does not exist: {collection}")
        client.flush(collection_name=collection)
        rows = _fleet_rows(client, collection, fleet_id)
        digest = _row_digest(rows)
        properties = (
            client.describe_collection(collection_name=collection).get("properties")
            or {}
        )
        frozen_at = properties.get("frozen_at") or datetime.now(UTC).isoformat()
        client.alter_collection_properties(
            collection_name=collection,
            properties={"frozen": "true", "frozen_at": frozen_at},
        )
        client.release_collection(collection_name=collection)
    finally:
        client.close()
    path = (
        memory_dir
        / "fleet"
        / "_internal"
        / "freeze"
        / f"{memory_version}.manifest.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "memory_version": memory_version,
                "fleet_id": fleet_id,
                "fleet_collection": collection,
                "fleet_rows_sha256": digest,
                "robots": manifests,
                "frozen_at": frozen_at,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    errors = check_fleet_freeze(memory_dir, memory_version=memory_version)
    if errors:
        raise ValueError("fleet freeze is inconsistent: " + "; ".join(errors))
    return path


def check_fleet_freeze(memory_dir: Path, *, memory_version: str) -> list[str]:
    path = (
        memory_dir
        / "fleet"
        / "_internal"
        / "freeze"
        / f"{memory_version}.manifest.json"
    )
    if not path.is_file():
        return [f"fleet freeze manifest is missing: {path}"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    for robot, manifest_path in manifest["robots"].items():
        errors.extend(
            check_freeze(
                robot=robot,
                version=memory_version,
                memory_dir=memory_dir,
            )
        )
    client = MilvusClient(uri=str(memory_dir / "fleet" / ".milvus" / "fleet.db"))
    try:
        collection = manifest["fleet_collection"]
        if not client.has_collection(collection_name=collection):
            errors.append(f"fleet collection is missing: {collection}")
            return errors
        properties = (
            client.describe_collection(collection_name=collection).get("properties")
            or {}
        )
        if str(properties.get("frozen", "false")).lower() != "true":
            errors.append("fleet collection is not frozen")
        if properties.get("frozen_at") != manifest["frozen_at"]:
            errors.append("fleet frozen_at differs from manifest")
        rows = _fleet_rows(client, collection, manifest["fleet_id"])
        if _row_digest(rows) != manifest["fleet_rows_sha256"]:
            errors.append("fleet rows differ from manifest")
    finally:
        client.close()
    return errors
