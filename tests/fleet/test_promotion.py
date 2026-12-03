# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from memory_kernel.episode.milvus_sink import VECTOR_DIM, MilvusEpisodeSink
from memory_kernel.episode.model import Episode, EpisodeAssets
from memory_kernel.episode.search_tool import EpisodeSearchTool
from memory_kernel.episode.writer import EpisodeWriter
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.promotion import FleetManager
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

UTC = timezone.utc
VERSION = "fleet-v1"


class Encoder:
    def encode(self, text: str = "", image_uris: list[str] | None = None) -> dict:
        return {
            "vector": [1.0] + [0.0] * (VECTOR_DIM - 1),
            "model": EMBEDDING_MODEL_ID,
            "dim": VECTOR_DIM,
        }


def _episode(store: AGFSBackend, robot: str, embodiment: str, episode_id: str) -> Episode:
    return Episode(
        episode_id=episode_id,
        cell_tag=episode_id,
        robot=robot,
        suite="fleet",
        regime="task",
        task_id=0,
        seed=0,
        task_language="shared successful grasp",
        outcome="success",
        confidence="verified",
        memory_ids=["family-a"],
        memory_version=VERSION,
        embedding_model=EMBEDDING_MODEL_ID,
        embodiment_id=embodiment,
        source_robot=robot,
        fleet_id="fleet-a",
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
        stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
        assets=EpisodeAssets(first_frame=store.put_frame(b"shared-frame")),
    )


def _robot(memory_dir: Path, robot: str, embodiment: str, episode_id: str) -> None:
    root = memory_dir / robot
    store = AGFSBackend(
        root,
        agfs_endpoint="http://127.0.0.1:1",
        robot=robot,
        record_episodes=True,
    )
    (root / "global").mkdir(parents=True)
    (root / "global" / "deployment.md").write_text("fleet\n", encoding="utf-8")
    episode = _episode(store, robot, embodiment, episode_id)
    uri = EpisodeWriter(store).write(episode)
    sink = MilvusEpisodeSink(Encoder(), memory_root=root)
    sink.upsert(episode, uri)
    sink.close()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "global"], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=T26", "-c", "user.email=t26@example.invalid", "commit", "-qm", "fleet corpus"],
        check=True,
    )


def test_promotion_demotion_and_private_isolation(tmp_path: Path) -> None:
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
    assert promoted["experience"]["source_robots"] == ["robot-a", "robot-b"]
    assert manager.promote("family-a")["status"] == "promoted"
    assert len(manager.search("shared grasp")) == 1
    assert manager.snapshot_records({"family-a"})[0]["source_robots"] == ["robot-a", "robot-b"]
    assert manager.snapshot_records({"family-b"}) == []

    private = EpisodeSearchTool(
        robot="robot-b",
        memory_version=VERSION,
        embedding_client=Encoder(),
        milvus_client=__import__("pymilvus").MilvusClient(
            uri=str(memory_dir / "robot-b" / ".milvus" / "episodes.db")
        ),
        episodes_dir=memory_dir / "robot-b" / "_internal" / "agfs" / "episodes",
    )
    result = private.search_episodes(query_text="shared grasp").to_dict()
    assert [item["episode_id"] for item in result["episodes"]] == ["episode-b"]
    manager.demote(promoted["experience"]["experience_id"])
    assert manager.search("shared grasp") == []
    audit = memory_dir / "fleet" / "_internal" / "fleet-audit" / f"{VERSION}.jsonl"
    actions = [json.loads(line)["action"] for line in audit.read_text().splitlines()]
    assert "promote" in actions
    assert "demote" in actions
    manager.close()


def test_single_and_heterogeneous_robots_do_not_auto_promote(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    _robot(memory_dir, "robot-a", "dog-v1", "episode-a")
    manager = FleetManager(
        memory_dir,
        memory_version=VERSION,
        fleet_id="fleet-a",
        embedding_client=Encoder(),
    )
    assert manager.promote("family-a")["status"] == "manual_review"
    _robot(memory_dir, "robot-b", "dog-v2", "episode-b")
    assert manager.promote("family-a")["status"] == "manual_review"
    assert manager.search("shared grasp") == []
    candidates = list((memory_dir / "fleet" / "_internal" / "fleet-candidates" / VERSION).glob("*.json"))
    assert candidates
    manager.close()
