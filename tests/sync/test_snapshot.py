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
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from memory_kernel.episode.milvus_sink import VECTOR_DIM, MilvusEpisodeSink
from memory_kernel.episode.model import Episode, EpisodeAssets
from memory_kernel.episode.writer import EpisodeWriter
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.sync.snapshot import apply_snapshot, publish_snapshot
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

UTC = timezone.utc
REPO = Path(__file__).resolve().parents[2]


class Encoder:
    def encode(self, text: str = "", image_uris: list[str] | None = None) -> dict:
        return {
            "vector": [1.0] + [0.0] * (VECTOR_DIM - 1),
            "model": EMBEDDING_MODEL_ID,
            "dim": VECTOR_DIM,
        }


def _source(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "source" / "robot-a"
    store = AGFSBackend(
        root,
        agfs_endpoint="http://127.0.0.1:1",
        robot="robot-a",
        record_episodes=True,
    )
    (root / "global").mkdir(parents=True)
    (root / "global" / "deployment.md").write_text("original canonical\n", encoding="utf-8")
    episode = Episode(
        episode_id="snapshot-episode",
        cell_tag="snapshot-cell",
        robot="robot-a",
        suite="sync",
        regime="task",
        task_id=0,
        seed=0,
        task_language="snapshot episode",
        outcome="success",
        confidence="verified",
        memory_ids=[],
        memory_version="sync-v1",
        embedding_model=EMBEDDING_MODEL_ID,
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
        stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
        assets=EpisodeAssets(first_frame=store.put_frame(b"snapshot-frame")),
    )
    uri = EpisodeWriter(store).write(episode)
    sink = MilvusEpisodeSink(Encoder(), memory_root=root)
    sink.upsert(episode, uri)
    sink.close()
    freeze = root / "_internal" / "freeze"
    freeze.mkdir(parents=True)
    (freeze / "agfs-readonly.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "versions": {
                    "sync-v1": {
                        "corpus_root": str(root),
                        "episodes_dir": str(root / "_internal" / "agfs" / "episodes" / "sync-v1"),
                        "frozen_at": "2026-12-03T00:00:00+00:00",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    package = publish_snapshot(
        root, memory_version="sync-v1", output=tmp_path / "snapshot.tar.gz"
    )
    return root, package


def test_snapshot_apply_is_portable_and_complete(tmp_path: Path) -> None:
    source, package = _source(tmp_path)
    with tarfile.open(package, "r:gz") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
    assert manifest["robot"] == "robot-a"
    assert len(manifest["index_records"]) == 1

    target = tmp_path / "target" / "robot-a"
    apply_snapshot(package, target)
    assert (target / "global" / "deployment.md").read_text() == "original canonical\n"
    freeze = json.loads((target / "_internal" / "freeze" / "agfs-readonly.json").read_text())
    assert freeze["versions"]["sync-v1"]["corpus_root"] == str(target)
    assert str(source) not in (target / "_internal" / "freeze" / "agfs-readonly.json").read_text()


def test_corruption_and_kill_preserve_existing_tree(tmp_path: Path) -> None:
    _, package = _source(tmp_path)
    target = tmp_path / "target" / "robot-a"
    apply_snapshot(package, target)
    before = {str(path.relative_to(target)): path.read_bytes() for path in target.rglob("*") if path.is_file()}
    corrupted = tmp_path / "corrupted.tar.gz"
    with tarfile.open(package, "r:gz") as source, tarfile.open(corrupted, "w:gz") as output:
        for member in source.getmembers():
            content = source.extractfile(member).read()
            if member.name == "payload/global/deployment.md":
                content = b"corrupted\n"
            member.size = len(content)
            output.addfile(member, io.BytesIO(content))
    with pytest.raises(ValueError, match="hash mismatch"):
        apply_snapshot(corrupted, target)
    assert before == {str(path.relative_to(target)): path.read_bytes() for path in target.rglob("*") if path.is_file()}

    code = (
        "import os; "
        "import memory_kernel.sync.snapshot as snapshot; "
        "snapshot._atomic_exchange=lambda *args: os.kill(os.getpid(), 9); "
        "snapshot.apply_snapshot(__import__('pathlib').Path("
        f"{str(package)!r}), "
        f"__import__('pathlib').Path({str(target)!r}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == -9, completed.stderr
    assert before == {str(path.relative_to(target)): path.read_bytes() for path in target.rglob("*") if path.is_file()}
