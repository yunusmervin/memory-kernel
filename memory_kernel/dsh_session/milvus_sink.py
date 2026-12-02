# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Derived Milvus index for canonical DSH session records."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pymilvus import DataType, MilvusClient

from memory_kernel.dsh_session.model import DshSession
from memory_kernel.dsh_session.store import DshSessionStore
from memory_kernel.episode.milvus_sink import (
    MAX_MEMORY_IDS,
    VECTOR_DIM,
    EpisodeEncoder,
    default_milvus_uri,
)
from memory_kernel.utils.config import EMBEDDING_MODEL_ID


def dsh_session_collection_name(memory_version: str) -> str:
    if not memory_version:
        raise ValueError("memory_version must not be empty")
    return f"dsh_sessions__{re.sub(r'[^A-Za-z0-9_]', '_', memory_version)}"


class MilvusDshSessionSink:
    def __init__(
        self,
        embedding_client: EpisodeEncoder,
        *,
        memory_root: str | Path | None = None,
        milvus_uri: str | None = None,
        client: MilvusClient | None = None,
    ) -> None:
        self._owns_client = client is None
        if client is None:
            if milvus_uri is None:
                if memory_root is None:
                    raise ValueError("memory_root is required for the local Milvus DB")
                milvus_uri = default_milvus_uri(memory_root)
            client = MilvusClient(uri=milvus_uri)
        self._embedding_client = embedding_client
        self._client = client
        self._known_collections: dict[str, str] = {}

    @property
    def client(self) -> MilvusClient:
        return self._client

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
            self._owns_client = False

    def _assert_collection_writable(self, collection_name: str) -> None:
        description = self._client.describe_collection(collection_name=collection_name)
        properties = description.get("properties") or {}
        if str(properties.get("frozen", "false")).lower() == "true":
            raise RuntimeError(f"Milvus collection {collection_name!r} is frozen")

    def _ensure_collection(self, memory_version: str, embedding_model: str) -> str:
        collection_name = dsh_session_collection_name(memory_version)
        known_model = self._known_collections.get(collection_name)
        if known_model is not None:
            self._assert_collection_writable(collection_name)
            if known_model != embedding_model:
                raise ValueError(
                    f"collection {collection_name!r} uses embedding model "
                    f"{known_model!r}, not {embedding_model!r}"
                )
            return collection_name
        if self._client.has_collection(collection_name=collection_name):
            description = self._client.describe_collection(
                collection_name=collection_name
            )
            properties = description.get("properties") or {}
            if str(properties.get("frozen", "false")).lower() == "true":
                raise RuntimeError(f"Milvus collection {collection_name!r} is frozen")
            if properties.get("embedding_model") != embedding_model:
                raise ValueError(
                    f"collection {collection_name!r} does not use embedding model "
                    f"{embedding_model!r}"
                )
        else:
            schema = self._client.create_schema(
                auto_id=False,
                enable_dynamic_field=False,
            )
            schema.add_field(
                field_name="session_key",
                datatype=DataType.VARCHAR,
                max_length=160,
                is_primary=True,
            )
            schema.add_field(
                field_name="vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=VECTOR_DIM,
            )
            schema.add_field(
                field_name="session_id",
                datatype=DataType.VARCHAR,
                max_length=128,
            )
            schema.add_field(field_name="turn", datatype=DataType.INT64)
            schema.add_field(
                field_name="robot",
                datatype=DataType.VARCHAR,
                max_length=64,
                is_partition_key=True,
            )
            schema.add_field(
                field_name="memory_ids",
                datatype=DataType.ARRAY,
                element_type=DataType.VARCHAR,
                max_capacity=MAX_MEMORY_IDS,
                max_length=128,
            )
            schema.add_field(
                field_name="session_uri",
                datatype=DataType.VARCHAR,
                max_length=512,
            )
            index_params = self._client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            for field_name in ("session_id", "turn", "robot"):
                index_params.add_index(field_name=field_name, index_type="INVERTED")
            self._client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
                consistency_level="Strong",
                properties={"embedding_model": embedding_model},
            )
        self._known_collections[collection_name] = embedding_model
        return collection_name

    def _encode(self, session: DshSession) -> list[float]:
        response = self._embedding_client.encode(text=session.summary, image_uris=[])
        if response.get("model") != session.embedding_model:
            raise ValueError(
                f"embedding model mismatch for DSH session {session.session_key!r}: "
                f"{response.get('model')!r} != {session.embedding_model!r}"
            )
        vector = response.get("vector")
        if (
            not isinstance(vector, list)
            or response.get("dim") != VECTOR_DIM
            or len(vector) != VECTOR_DIM
        ):
            raise ValueError(f"DSH session embedding must have dimension {VECTOR_DIM}")
        return [float(value) for value in vector]

    @staticmethod
    def _row(session: DshSession, vector: list[float]) -> dict[str, Any]:
        return {
            "session_key": session.session_key,
            "session_id": session.session_id,
            "turn": session.turn,
            "robot": session.robot,
            "memory_ids": session.memory_ids,
            "session_uri": session.session_uri,
            "vector": vector,
        }

    def upsert(self, session: DshSession) -> None:
        collection_name = self._ensure_collection(
            session.memory_version, session.embedding_model
        )
        self._assert_collection_writable(collection_name)
        row = self._row(session, self._encode(session))
        self._assert_collection_writable(collection_name)
        self._client.upsert(collection_name=collection_name, data=[row])


def rebuild_dsh_session_index(
    *,
    store: DshSessionStore,
    memory_version: str,
    embedding_client: EpisodeEncoder,
    memory_root: str | Path | None = None,
    milvus_uri: str | None = None,
) -> int:
    records = store.records(memory_version)
    sink = MilvusDshSessionSink(
        embedding_client,
        memory_root=memory_root or store.root,
        milvus_uri=milvus_uri,
    )
    try:
        collection_name = dsh_session_collection_name(memory_version)
        if sink.client.has_collection(collection_name=collection_name):
            sink._assert_collection_writable(collection_name)
            sink.client.drop_collection(collection_name=collection_name)
        if records:
            sink._ensure_collection(memory_version, EMBEDDING_MODEL_ID)
            for session in records:
                sink.upsert(session)
        else:
            sink._ensure_collection(memory_version, EMBEDDING_MODEL_ID)
        return len(records)
    finally:
        sink.close()
