# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import asyncio
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from memory_kernel.dsh_session.milvus_sink import (
    MilvusDshSessionSink,
    dsh_session_collection_name,
    rebuild_dsh_session_index,
)
from memory_kernel.dsh_session.model import DshSession
from memory_kernel.dsh_session.search_tool import DshSessionSearchTool
from memory_kernel.dsh_session.store import DshSessionStore
from memory_kernel.episode.milvus_sink import VECTOR_DIM
from memory_kernel.utils.config import EMBEDDING_MODEL_ID
from tests.mcp_server.test_mcp_server import (
    TOKENS,
    VERSION,
    RunningMcp,
    _call,
    _payload,
    kernel,  # noqa: F401
)

UTC = timezone.utc


class Encoder:
    def encode(self, text: str = "", image_uris: list[str] | None = None) -> dict:
        return {
            "vector": [1.0] + [0.0] * (VECTOR_DIM - 1),
            "model": EMBEDDING_MODEL_ID,
            "dim": VECTOR_DIM,
        }


def session(*, session_id: str = "session-a", turn: int = 3) -> DshSession:
    return DshSession(
        session_id=session_id,
        turn=turn,
        robot="libero",
        memory_version=VERSION,
        embedding_model=EMBEDDING_MODEL_ID,
        created_at=datetime(2026, 11, 24, tzinfo=UTC),
        summary="Review the deployment checklist",
        payload={
            "kind": "conversation",
            "messages": [{"role": "assistant", "content": "Check the MCP health"}],
            "nested": {"preserved": True},
        },
        memory_ids=["global_deployment"],
    )


def test_schema_store_round_trip_idempotence_and_conflicts(tmp_path: Path) -> None:
    root = tmp_path / "memory" / "libero"
    root.mkdir(parents=True)
    store = DshSessionStore(root)
    record = session()
    uri = store.write(record)
    assert uri == (
        f"agfs://dsh-sessions/{VERSION}/session-a/3.json"
    )
    assert store.write(record) == uri
    path = root / "_internal" / "agfs" / "dsh-sessions" / VERSION / "session-a" / "3.json"
    assert path.is_file()
    assert store.read(
        session_id="session-a", turn=3, memory_version=VERSION
    ).payload == record.payload

    with pytest.raises(FileExistsError):
        store.write(record.model_copy(update={"summary": "different"}))
    with pytest.raises(ValueError, match="robot"):
        store.write(record.model_copy(update={"robot": "robotwin"}))
    with pytest.raises(ValueError, match="timezone"):
        DshSession.model_validate({
            **record.model_dump(),
            "created_at": datetime(2026, 11, 24),
        })


def test_milvus_search_read_and_rebuild(tmp_path: Path) -> None:
    root = tmp_path / "memory" / "libero"
    root.mkdir(parents=True)
    store = DshSessionStore(root)
    record = session()
    store.write(record)
    other = session(session_id="session-b", turn=1).model_copy(
        update={"summary": "Discuss robot calibration"}
    )
    store.write(other)
    sink = MilvusDshSessionSink(Encoder(), memory_root=root)
    try:
        sink.upsert(record)
        sink.upsert(other)
        search = DshSessionSearchTool(
            robot="libero",
            memory_version=VERSION,
            embedding_client=Encoder(),
            milvus_client=sink.client,
            store=store,
        )
        found = search.search_dsh_sessions(
            query_text="deployment", session_id="session-a", top_k=1
        ).to_dict()
        assert found["sessions"][0]["session_key"] == "session-a:3"
        assert found["sessions"][0]["summary"] == "Review the deployment checklist"
        assert found["sessions"][0]["session_uri"] == record.session_uri
        assert "payload" not in found["sessions"][0]

        assert rebuild_dsh_session_index(
            store=store,
            memory_version=VERSION,
            embedding_client=Encoder(),
        ) == 2
        assert sink.client.get_collection_stats(
            dsh_session_collection_name(VERSION)
        )["row_count"] == 2
    finally:
        sink.close()


def test_mcp_record_search_read_and_permissions(kernel) -> None:  # noqa: F811
    shutil.rmtree(kernel.config.episodes_dir)
    record = session().model_dump(mode="json")
    with RunningMcp(kernel.service, tokens=TOKENS) as running:
        reader_write = asyncio.run(
            _call(running.url, "reader-secret", "record_dsh_session", {"session": record})
        )
        assert _payload(reader_write) == {"error": "admin_token_required"}

        recorded = asyncio.run(
            _call(running.url, "admin-secret", "record_dsh_session", {"session": record})
        )
        assert _payload(recorded)["session_uri"] == session().session_uri

        rebuilt = kernel.service.rebuild_index()
        assert rebuilt["episodes_rebuilt"] == 0
        assert rebuilt["dsh_sessions_rebuilt"] == 1
        assert not kernel.config.episodes_dir.exists()

        found = asyncio.run(
            _call(
                running.url,
                "reader-secret",
                "search_dsh_sessions",
                {"query_text": "deployment", "session_id": "session-a", "top_k": 1},
            )
        )
        assert _payload(found)["sessions"][0]["session_key"] == "session-a:3"

        read = asyncio.run(
            _call(
                running.url,
                "reader-secret",
                "read_dsh_session",
                {"session_id": "session-a", "turn": 3},
            )
        )
        assert _payload(read)["session"]["payload"] == session().payload

    with RunningMcp(kernel.service, tokens=TOKENS, read_only=True) as running:
        rejected = asyncio.run(
            _call(running.url, "admin-secret", "record_dsh_session", {"session": record})
        )
        assert _payload(rejected) == {"error": "read_only_mode"}
