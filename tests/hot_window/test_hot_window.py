# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from memory_kernel.episode.milvus_sink import VECTOR_DIM, MilvusEpisodeSink
from memory_kernel.episode.model import Episode, EpisodeAssets
from memory_kernel.episode.writer import EpisodeWriter
from memory_kernel.hot_window import filter_snapshot, hot_window_from_environment
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.sync.snapshot import apply_snapshot, publish_snapshot
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

UTC = timezone.utc


class Encoder:
    def encode(self, text: str = "", image_uris: list[str] | None = None) -> dict:
        return {
            "vector": [1.0] + [0.0] * (VECTOR_DIM - 1),
            "model": EMBEDDING_MODEL_ID,
            "dim": VECTOR_DIM,
        }


def _package(tmp_path: Path) -> Path:
    root = tmp_path / "source" / "robot-a"
    store = AGFSBackend(
        root,
        agfs_endpoint="http://127.0.0.1:1",
        robot="robot-a",
        record_episodes=True,
    )
    for family in ("family-a", "family-b"):
        path = root / "task-family" / f"{family}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{family}\n", encoding="utf-8")
    (root / "global").mkdir()
    (root / "global" / "deployment.md").write_text("global\n", encoding="utf-8")
    (root / "MEMORY.md").write_text("stale index\n", encoding="utf-8")
    episodes = []
    for episode_id, family, day in (
        ("recent-a", "family-a", 9),
        ("old-a", "family-a", 1),
        ("recent-b", "family-b", 9),
    ):
        episode = Episode(
            episode_id=episode_id,
            cell_tag=episode_id,
            robot="robot-a",
            suite="sync",
            regime="task",
            task_id=0,
            seed=0,
            task_language=episode_id,
            outcome="success",
            confidence="verified",
            memory_ids=[family],
            memory_version="sync-v1",
            embedding_model=EMBEDDING_MODEL_ID,
            created_at=datetime(2026, 12, day, tzinfo=UTC),
            stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
            assets=EpisodeAssets(first_frame=store.put_frame(episode_id.encode())),
        )
        uri = EpisodeWriter(store).write(episode)
        episodes.append((episode, uri))
    sink = MilvusEpisodeSink(Encoder(), memory_root=root)
    sink.upsert_many(episodes)
    sink.close()
    return publish_snapshot(
        root, memory_version="sync-v1", output=tmp_path / "snapshot.tar.gz"
    )


def test_hot_window_filters_dates_families_frames_and_index(tmp_path: Path) -> None:
    package = _package(tmp_path)
    filtered = filter_snapshot(
        package,
        tmp_path / "hot.tar.gz",
        task_families={"family-a"},
        now=datetime(2026, 12, 10, tzinfo=UTC),
    )
    with tarfile.open(filtered, "r:gz") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        names = set(manifest["files"])
    assert "task-family/family-a.md" in names
    assert "task-family/family-b.md" not in names
    assert "global/deployment.md" in names
    assert "MEMORY.md" not in names
    assert "_internal/agfs/episodes/sync-v1/recent-a.json" in names
    assert "_internal/agfs/episodes/sync-v1/old-a.json" not in names
    assert "_internal/agfs/episodes/sync-v1/recent-b.json" not in names
    assert len(manifest["index_records"]) == 1
    assert manifest["index_records"][0]["episode_id"] == "recent-a"
    assert manifest["hot_window"]["episodes"] == 1
    assert manifest["hot_window"]["frames"] == 1

    target = tmp_path / "target" / "robot-a"
    apply_snapshot(filtered, target)
    assert (target / "_internal" / "agfs" / "episodes" / "sync-v1" / "recent-a.json").is_file()
    assert not (target / "_internal" / "agfs" / "episodes" / "sync-v1" / "old-a.json").exists()


def test_hot_window_configuration_and_missing_frames_fail(tmp_path: Path) -> None:
    package = _package(tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        filter_snapshot(package, tmp_path / "empty.tar.gz", task_families=set())
    with pytest.raises(ValueError, match="positive"):
        filter_snapshot(package, tmp_path / "zero.tar.gz", days=0, task_families={"family-a"})

    with tarfile.open(package, "r:gz") as source, tarfile.open(
        tmp_path / "broken.tar.gz", "w:gz"
    ) as output:
        for member in source.getmembers():
            if member.name == "manifest.json":
                manifest = json.load(source.extractfile(member))
                manifest["index_records"][0]["episode_id"] = "recent-a"
                content = json.dumps(manifest).encode()
                member.size = len(content)
                output.addfile(member, io.BytesIO(content))
            elif member.name.startswith("payload/_internal/agfs/frames/"):
                continue
            else:
                output.addfile(member, source.extractfile(member))
    with pytest.raises(ValueError, match="missing referenced frame"):
        filter_snapshot(
            tmp_path / "broken.tar.gz",
            tmp_path / "filtered.tar.gz",
            task_families={"family-a"},
            now=datetime(2026, 12, 10, tzinfo=UTC),
        )


def test_hot_window_environment(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_HOT_WINDOW_DAYS", "14")
    monkeypatch.setenv("MEMORY_TASK_FAMILIES", "family-a, family-b")
    assert hot_window_from_environment() == (14, {"family-a", "family-b"})
    monkeypatch.setenv("MEMORY_TASK_FAMILIES", "")
    with pytest.raises(ValueError):
        hot_window_from_environment()
