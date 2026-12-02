# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Read-only semantic retrieval over the DSH session index."""

from __future__ import annotations

import json
import math
from typing import Annotated, Any

from pydantic import Field

from memory_kernel.dsh_session.milvus_sink import dsh_session_collection_name
from memory_kernel.dsh_session.store import DshSessionStore
from memory_kernel.episode.milvus_sink import VECTOR_DIM, EpisodeEncoder
from memory_kernel.tools import ToolResult, tool

_OUTPUT_FIELDS = [
    "session_key",
    "session_id",
    "turn",
    "robot",
    "memory_ids",
    "session_uri",
]


def _quoted(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


class DshSessionSearchTool:
    def __init__(
        self,
        *,
        robot: str,
        memory_version: str,
        embedding_client: EpisodeEncoder | None,
        milvus_client: Any,
        store: DshSessionStore,
    ) -> None:
        self._robot = robot
        self._memory_version = memory_version
        self._collection_name = dsh_session_collection_name(memory_version)
        self._embedding_client = embedding_client
        self._milvus_client = milvus_client
        self._store = store

    def _query_vector(self, query_text: str) -> list[float]:
        if self._embedding_client is None:
            raise RuntimeError("embedding service is not configured")
        response = self._embedding_client.encode(text=query_text, image_uris=[])
        vector = response.get("vector")
        if (
            not isinstance(vector, list)
            or len(vector) != VECTOR_DIM
            or response.get("dim") != VECTOR_DIM
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            )
        ):
            raise ValueError(
                f"DSH session query embedding must have dimension {VECTOR_DIM}"
            )
        return [float(value) for value in vector]

    def _summary(self, hit: dict[str, Any]) -> dict[str, Any]:
        entity = hit.get("entity") or {}
        summary = dict(entity)
        for key, value in hit.items():
            if key != "entity":
                summary.setdefault(key, value)
        session = self._store.read(
            session_id=summary["session_id"],
            turn=summary["turn"],
            memory_version=self._memory_version,
        )
        if session.session_key != summary.get("session_key") or session.robot != self._robot:
            raise ValueError(
                f"DSH session metadata does not match search hit: {session.session_uri}"
            )
        summary["summary"] = session.summary
        return summary

    @tool(readonly=True)
    def search_dsh_sessions(
        self,
        query_text: str,
        session_id: str | None = None,
        top_k: Annotated[int, Field(strict=True, ge=1, le=100)] = 5,
    ) -> ToolResult:
        """Return DSH session summaries and URIs; read full JSON separately."""
        query_text = query_text.strip()
        if not query_text:
            raise ValueError("query_text must not be empty")
        try:
            filters = [f"robot == {_quoted(self._robot)}"]
            if session_id is not None:
                filters.append(f"session_id == {_quoted(session_id)}")
            matches = self._milvus_client.search(
                collection_name=self._collection_name,
                data=[self._query_vector(query_text)],
                anns_field="vector",
                filter=" and ".join(filters),
                limit=top_k,
                output_fields=_OUTPUT_FIELDS,
                search_params={"metric_type": "COSINE"},
            )
            hits = matches[0] if matches else []
            return ToolResult(
                data={"sessions": [self._summary(hit) for hit in hits]}
            )
        except Exception as exc:
            return ToolResult(
                data={
                    "error": "dsh_session_search_unavailable",
                    "detail": f"{type(exc).__name__}: {exc}",
                    "robot": self._robot,
                    "memory_version": self._memory_version,
                }
            )
