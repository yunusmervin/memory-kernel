# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

from pathlib import Path

import pytest
from pymilvus import MilvusClient

from memory_kernel.fleet_freeze import check_fleet_freeze, freeze_fleet_version
from memory_kernel.hot_window import filter_snapshot
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.memory.manager import FileSystemBackend
from memory_kernel.promotion import FleetManager
from memory_kernel.service import MemoryKernelConfig, MemoryKernelService
from memory_kernel.sync.snapshot import apply_snapshot, publish_snapshot
from tests.fleet.test_promotion import VERSION, Encoder, _robot


def test_snapshot_scope_and_combined_freeze(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    _robot(memory_dir, "robot-a", "dog-v1", "episode-a")
    _robot(memory_dir, "robot-b", "dog-v1", "episode-b")
    manager = FleetManager(
        memory_dir,
        memory_version=VERSION,
        fleet_id="fleet-a",
        embedding_client=Encoder(),
    )
    promoted = manager.promote("family-a")
    assert promoted["status"] == "promoted"
    package = publish_snapshot(
        memory_dir / "robot-a",
        memory_version=VERSION,
        output=tmp_path / "fleet.tar.gz",
        fleet_records=manager.snapshot_records({"family-a"}),
    )
    filtered = filter_snapshot(
        package,
        tmp_path / "fleet-hot.tar.gz",
        task_families={"family-a"},
    )
    target = tmp_path / "restored" / "robot-a"
    apply_snapshot(filtered, target)
    config = MemoryKernelConfig(
        memory_dir=target.parent,
        robot="robot-a",
        memory_version=VERSION,
        profile="edge",
        fleet_id="fleet-a",
    )
    store = AGFSBackend(
        target,
        agfs_endpoint="http://127.0.0.1:1",
        robot="robot-a",
        record_episodes=True,
    )
    (target / ".milvus").mkdir(exist_ok=True)
    service = MemoryKernelService(
        config=config,
        backend=FileSystemBackend(target, memory_access="inbox_write"),
        episode_store=store,
        milvus_client=MilvusClient(uri=config.resolved_milvus_uri),
        embedding_client=Encoder(),
    )
    result = service.search_episodes(query_text="shared grasp", scope="fleet")
    assert result["episodes"][0]["source_robots"] == ["robot-a", "robot-b"]
    assert result["episodes"][0]["scope"] == "fleet"
    service.close()
    manager.close()

    manifest = freeze_fleet_version(
        memory_dir, memory_version=VERSION, fleet_id="fleet-a"
    )
    assert manifest.is_file()
    assert check_fleet_freeze(memory_dir, memory_version=VERSION) == []
    frozen = FleetManager(
        memory_dir,
        memory_version=VERSION,
        fleet_id="fleet-a",
        embedding_client=Encoder(),
    )
    with pytest.raises(RuntimeError, match="frozen"):
        frozen.promote("family-a")
    frozen.close()
