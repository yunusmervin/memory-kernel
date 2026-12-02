# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import json

import pytest

from memory_kernel.dsh_session.milvus_sink import (
    MilvusDshSessionSink,
    dsh_session_collection_name,
)
from memory_kernel.dsh_session.store import DshSessionStore
from memory_kernel.memory.freeze import check_freeze, freeze_memory_version
from tests.dsh_session.test_dsh_session import Encoder, session
from tests.episode.test_freeze import VERSION, snapshot  # noqa: F401


def test_dsh_sessions_freeze_with_corpus_and_episode(snapshot) -> None:  # noqa: F811
    store = DshSessionStore(snapshot.root)
    record = session().model_copy(update={"memory_version": VERSION})
    store.write(record)
    sink = MilvusDshSessionSink(Encoder(), memory_root=snapshot.root)
    sink.upsert(record)
    try:
        path = freeze_memory_version(**snapshot.kwargs)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["dsh_sessions_collection"] == dsh_session_collection_name(
            VERSION
        )
        assert manifest["dsh_sessions_row_count"] == 1
        assert manifest["dsh_sessions_sha256"] == {
            "session-a/3.json": manifest["dsh_sessions_sha256"]["session-a/3.json"]
        }
        assert check_freeze(**snapshot.kwargs) == []

        with pytest.raises(PermissionError, match="frozen"):
            store.write(record.model_copy(update={"turn": 4}))
        with pytest.raises(RuntimeError, match="frozen"):
            sink.upsert(record)
    finally:
        sink.close()
