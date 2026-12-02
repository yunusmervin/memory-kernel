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
from pymilvus import MilvusClient

from memory_kernel.embedding.server import read_image_uri
from memory_kernel.episode.milvus_sink import VECTOR_DIM
from memory_kernel.episode.model import Episode, EpisodeAssets
from memory_kernel.mcp_server import validate_bind_host
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.memory.manager import FileSystemBackend
from memory_kernel.service import MemoryKernelConfig, MemoryKernelService
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

UTC = timezone.utc
VERSION = "edge-test"
TOKENS = {"reader": "reader-secret", "admin": "admin-secret"}


class Encoder:
    def encode(self, text: str = "", image_uris: list[str] | None = None) -> dict:
        return {
            "vector": [1.0] + [0.0] * (VECTOR_DIM - 1),
            "model": EMBEDDING_MODEL_ID,
            "dim": VECTOR_DIM,
        }


def _service(tmp_path: Path, *, embedding: bool = True) -> MemoryKernelService:
    root = tmp_path / "memory" / "robot-a"
    (root / "global").mkdir(parents=True)
    (root / "task-family").mkdir()
    store = AGFSBackend(
        root,
        agfs_endpoint="http://127.0.0.1:1",
        robot="robot-a",
        record_episodes=True,
    )
    config = MemoryKernelConfig(
        memory_dir=tmp_path / "memory",
        robot="robot-a",
        memory_version=VERSION,
        profile="edge",
    )
    Path(config.resolved_milvus_uri).parent.mkdir()
    return MemoryKernelService(
        config=config,
        backend=FileSystemBackend(root, memory_access="inbox_write"),
        episode_store=store,
        milvus_client=MilvusClient(uri=config.resolved_milvus_uri),
        embedding_client=Encoder() if embedding else None,
    )


def _episode(service: MemoryKernelService, episode_id: str) -> Episode:
    return Episode(
        episode_id=episode_id,
        cell_tag="edge-cell",
        robot="robot-a",
        suite="edge_suite",
        regime="task",
        task_id=0,
        seed=0,
        task_language="inspect the local robot frame",
        outcome="success",
        confidence="verified",
        memory_ids=[],
        memory_version=VERSION,
        embedding_model=EMBEDDING_MODEL_ID,
        created_at=datetime(2026, 12, 2, tzinfo=UTC),
        stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
        assets=EpisodeAssets(
            first_frame=service.episode_store.put_frame(b"edge-frame")
        ),
    )


def test_edge_requires_local_milvus_and_loopback() -> None:
    with pytest.raises(ValueError, match="local Milvus Lite"):
        MemoryKernelConfig(profile="edge", milvus_uri="http://milvus:19530")
    with pytest.raises(ValueError, match="loopback"):
        validate_bind_host("0.0.0.0", TOKENS, profile="edge")
    validate_bind_host("127.0.0.1", TOKENS, profile="edge")


def test_edge_records_searches_and_appends_outbox(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        episode = _episode(service, "edge-episode")
        result = service.record_episode(episode=episode.model_dump(mode="json"))
        assert result["embedding_pending"] is False
        outbox = Path(result["outbox_path"])
        assert outbox.name == "2026-12-02.jsonl"
        reference = json.loads(outbox.read_text(encoding="utf-8"))
        assert reference["episode_id"] == episode.episode_id
        assert reference["frame_uris"] == [episode.assets.first_frame]
        assert service.search_episodes(query_text="local robot")["episodes"][0][
            "episode_id"
        ] == episode.episode_id
        with pytest.raises(RuntimeError, match="cannot execute merge_memory"):
            service.merge_memory(cell_tag="c", run_state_dir="r", solved=True)
    finally:
        service.close()


def test_edge_without_embedding_persists_and_names_fallback(tmp_path: Path) -> None:
    service = _service(tmp_path, embedding=False)
    try:
        episode = _episode(service, "pending-episode")
        result = service.record_episode(episode=episode.model_dump(mode="json"))
        assert result["embedding_pending"] is True
        canonical = (
            service.config.episodes_dir / VERSION / f"{episode.episode_id}.json"
        )
        assert canonical.is_file()
        reference = json.loads(Path(result["outbox_path"]).read_text(encoding="utf-8"))
        assert reference["embedding_pending"] is True
        unavailable = service.search_episodes(query_text="local robot")
        assert unavailable["error"] == "episode_search_unavailable"
        assert unavailable["semantic_search_available"] is False
        assert unavailable["fallback"] == "memory_grep"
    finally:
        service.close()


def test_edge_run_state_uses_the_same_outbox_path(tmp_path: Path) -> None:
    service = _service(tmp_path)
    run = tmp_path / "run"
    frame = run / "agentview.png" / "00.png"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"edge-frame")
    (run / "states.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "step_idx": 0,
                        "artifacts": ["agentview.png"],
                        "terminated": True,
                        "extras": {"task_language": "inspect the local robot frame"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    try:
        result = service.record_episode(
            run_state_dir=str(run),
            cell_tag="edge-cell",
            task_desc={"suite": "edge_suite", "task_id": 0},
            finish_result={"status": "success"},
            stats={"tool_calls": 1},
            elapsed_s=1,
            environment_success=True,
            created_at=datetime(2026, 12, 2, tzinfo=UTC),
        )
        assert result["embedding_pending"] is False
        assert Path(result["outbox_path"]).is_file()
        assert Episode.model_validate_json(
            (
                service.config.episodes_dir
                / VERSION
                / f"{result['episode_id']}.json"
            ).read_bytes()
        ).robot == "robot-a"
    finally:
        service.close()


def test_localfs_frame_resolution_stays_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "agfs"
    frame = root / "frames" / "sha256" / "aa" / "bb"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"frame")
    assert read_image_uri(
        "agfs://frames/sha256/aa/bb", localfs_root=root
    ) == b"frame"

    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    (root / "frames" / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes LocalFS root"):
        read_image_uri("agfs://frames/escape", localfs_root=root)
