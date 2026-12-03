# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from memory_kernel.episode.model import Episode, EpisodeAssets
from memory_kernel.episode.writer import EpisodeWriter
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.service import ingest_lock
from memory_kernel.sync.uploader import upload_outbox
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

UTC = timezone.utc


def _episode(store: AGFSBackend, index: int) -> Episode:
    return Episode(
        episode_id=f"episode-{index:03d}",
        cell_tag=f"cell-{index}",
        robot="robot-a",
        suite="sync",
        regime="task",
        task_id=index,
        seed=0,
        task_language=f"synchronize episode {index}",
        outcome="success",
        confidence="verified",
        memory_ids=[],
        memory_version="sync-v1",
        embedding_model=EMBEDDING_MODEL_ID,
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
        stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
        assets=EpisodeAssets(first_frame=store.put_frame(b"sync-frame")),
    )


def _root(tmp_path: Path) -> tuple[Path, AGFSBackend]:
    root = tmp_path / "robot-a"
    store = AGFSBackend(
        root,
        agfs_endpoint="http://127.0.0.1:1",
        robot="robot-a",
        record_episodes=True,
    )
    (root / "_internal" / "outbox").mkdir(parents=True, exist_ok=True)
    return root, store


def test_offset_resumes_without_duplicates(tmp_path: Path) -> None:
    root, store = _root(tmp_path)
    outbox = root / "_internal" / "outbox"
    for index in range(100):
        episode = _episode(store, index)
        EpisodeWriter(store).write(episode)
        with (outbox / "2026-12-03.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"episode_id": episode.episode_id}) + "\n")
    confirmed = []
    def failing(outgoing) -> None:
        confirmed.append(outgoing.episode.episode_id)
        if len(confirmed) == 51:
            raise ConnectionError("offline")

    failed = upload_outbox(root, failing)
    assert failed["uploaded"] == 50
    assert failed["pending"] == 50
    resumed = upload_outbox(root, lambda outgoing: confirmed.append(outgoing.episode.episode_id))
    assert resumed == {"uploaded": 50, "pending": 0, "error": None}
    assert len(set(confirmed)) == 100
    assert upload_outbox(root, lambda outgoing: None)["uploaded"] == 0


def test_single_rpent_outbox_is_adapted(tmp_path: Path) -> None:
    root, _ = _root(tmp_path)
    run = tmp_path / "run"
    frame = run / "agentview.png" / "00.png"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"rpent-frame")
    (run / "states.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "step_idx": 0,
                        "artifacts": ["agentview.png"],
                        "terminated": True,
                        "extras": {"task_language": "rpent frame"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    payload = {
        "tool": "record_episode",
        "memory_version": "sync-v1",
        "arguments": {
            "run_state_dir": str(run),
            "cell_tag": "rpent-cell",
            "task_desc": {"suite": "sync", "task_id": 0},
            "finish_result": {"status": "success"},
            "stats": {},
            "elapsed_s": 1,
            "environment_success": True,
            "created_at": "2026-12-03T00:00:00+00:00",
        },
    }
    (root / "_internal" / "outbox" / "rpent.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    confirmed = []
    result = upload_outbox(root, lambda outgoing: confirmed.append(outgoing))
    assert result["error"] is None
    assert confirmed[0].episode.robot == "robot-a"
    assert confirmed[0].episode.task_language == "rpent frame"
    assert list(confirmed[0].frames.values()) == [b"rpent-frame"]


def test_existing_episode_conflict_is_not_overwritten(tmp_path: Path) -> None:
    root, store = _root(tmp_path)
    episode = _episode(store, 0)
    EpisodeWriter(store).write(episode)
    with pytest.raises(FileExistsError, match="different content"):
        store.put_episode(
            memory_version=episode.memory_version,
            episode_id=episode.episode_id,
            payload=b"{}",
        )
    assert ingest_lock("robot-a") is ingest_lock("robot-a")
    assert ingest_lock("robot-a") is not ingest_lock("robot-b")
