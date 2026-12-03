# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Composition and delegation for the existing T0-T7 memory capabilities."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pymilvus import MilvusClient

from memory_kernel.dsh_session.milvus_sink import (
    MilvusDshSessionSink,
    dsh_session_collection_name,
    rebuild_dsh_session_index,
)
from memory_kernel.dsh_session.model import DshSession
from memory_kernel.dsh_session.search_tool import DshSessionSearchTool
from memory_kernel.dsh_session.store import DshSessionStore
from memory_kernel.embedding.client import EmbeddingClient
from memory_kernel.episode.hook import record_episode as record_run_episode
from memory_kernel.episode.milvus_sink import (
    MilvusEpisodeSink,
    episode_collection_name,
    rebuild_episode_index,
)
from memory_kernel.episode.model import Episode
from memory_kernel.episode.outbox import append_episode_outbox
from memory_kernel.episode.search_tool import EpisodeSearchTool
from memory_kernel.episode.writer import EpisodeWriter
from memory_kernel.fleet_freeze import freeze_fleet_version
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.memory.freeze import check_freeze, freeze_memory_version, robot_root
from memory_kernel.memory.freeze_state import (
    assert_episode_writable,
    read_freeze_config,
)
from memory_kernel.memory.manager import FileSystemBackend
from memory_kernel.promotion import FleetManager
from memory_kernel.session_memory.recall import PreferenceRecallTools
from memory_kernel.session_memory.service import (
    DEFAULT_OPERATOR_ID,
    create_session_memory_client,
)
from memory_kernel.tools import ToolResult
from memory_kernel.tools.common import CommonTools
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

_INGEST_LOCKS: dict[str, threading.Lock] = {}
_INGEST_LOCKS_GUARD = threading.Lock()


def ingest_lock(robot: str) -> threading.Lock:
    with _INGEST_LOCKS_GUARD:
        return _INGEST_LOCKS.setdefault(robot, threading.Lock())


@dataclass(frozen=True)
class MemoryKernelConfig:
    """Process configuration; paths always identify one robot's memory domain."""

    memory_dir: Path = Path("memory")
    robot: str = "libero"
    memory_version: str = "unversioned"
    corpus_dir: Path | None = None
    milvus_uri: str | None = None
    embedding_endpoint: str | None = None
    session_memory_endpoint: str | None = None
    operator_id: str = DEFAULT_OPERATOR_ID
    run_id: str = "memory_mcp"
    agfs_endpoint: str | None = None
    read_only: bool = False
    profile: Literal["full", "edge"] = "full"
    fleet_id: str | None = None

    def __post_init__(self) -> None:
        if self.profile not in {"full", "edge"}:
            raise ValueError(f"invalid profile: {self.profile!r}")
        if (
            not self.memory_version
            or self.memory_version in {".", ".."}
            or Path(self.memory_version).name != self.memory_version
            or "/" in self.memory_version
            or "\\" in self.memory_version
        ):
            raise ValueError(f"invalid memory_version: {self.memory_version!r}")
        if self.profile == "edge" and "://" in self.resolved_milvus_uri:
            raise ValueError("edge profile requires a local Milvus Lite file")

    @property
    def memory_root(self) -> Path:
        return robot_root(self.memory_dir, self.robot)

    @property
    def corpus_root(self) -> Path:
        if self.corpus_dir is not None:
            return self.corpus_dir.expanduser().resolve()
        versioned = self.memory_root / self.memory_version
        return versioned.resolve() if versioned.is_dir() else self.memory_root

    @property
    def resolved_milvus_uri(self) -> str:
        return self.milvus_uri or str(
            self.memory_root / ".milvus" / "episodes.db"
        )

    @property
    def episodes_dir(self) -> Path:
        return self.memory_root / "_internal" / "agfs" / "episodes"

    @property
    def dsh_sessions_dir(self) -> Path:
        return self.memory_root / "_internal" / "agfs" / "dsh-sessions"


class StartupCheckError(RuntimeError):
    """One or more required memory resources failed startup validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("memory MCP startup checks failed:\n- " + "\n- ".join(errors))


def startup_self_check(config: MemoryKernelConfig) -> list[str]:
    """Check every required resource and return all failures for fail-fast startup."""
    errors: list[str] = []
    try:
        root = config.memory_root
        corpus = config.corpus_root
        for name, path in (("LocalFS root", root), ("corpus root", corpus)):
            if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
                errors.append(f"{name} is not readable: {path}")
        if root.is_dir():
            list(root.iterdir())
        if not corpus.resolve().is_relative_to(root):
            errors.append(f"corpus root escapes robot memory: {corpus}")
    except Exception as exc:
        errors.append(f"AGFS/LocalFS root: {type(exc).__name__}: {exc}")

    client = None
    try:
        uri = config.resolved_milvus_uri
        if "://" not in uri and not Path(uri).exists():
            raise FileNotFoundError(f"local Milvus database does not exist: {uri}")
        client = MilvusClient(uri=uri)
        client.list_collections()
    except Exception as exc:
        errors.append(f"Milvus: {type(exc).__name__}: {exc}")
    finally:
        if client is not None:
            client.close()

    try:
        root = config.memory_root
        read_freeze_config(root)
        freeze_dir = root / "_internal" / "freeze"
        for path in sorted(freeze_dir.glob("*.manifest.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    raise ValueError("manifest must be a JSON object")
            except Exception as exc:
                errors.append(
                    f"freeze manifest {path}: {type(exc).__name__}: {exc}"
                )
    except Exception as exc:
        errors.append(f"freeze configuration: {type(exc).__name__}: {exc}")
    return errors


def grep_memory(
    backend: FileSystemBackend,
    *,
    pattern: str,
    path: str | Path,
    max_results: int,
) -> dict[str, Any]:
    """Search authorized canonical text files without crossing the robot boundary."""
    expression = re.compile(pattern)
    root = backend.root
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError(f"memory grep escapes robot memory: {path}")
    if not resolved.exists():
        return {"error": f"path not found: {resolved}", "matches": []}
    paths = [resolved] if resolved.is_file() else sorted(resolved.rglob("*"))
    matches = []
    for candidate in paths:
        if not candidate.is_file() or candidate.suffix not in {".md", ".json", ".jsonl"}:
            continue
        if not candidate.resolve().is_relative_to(root):
            continue
        try:
            backend.authorize_read(candidate)
        except PermissionError:
            continue
        for line_number, line in enumerate(
            candidate.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            if expression.search(line):
                matches.append(
                    {
                        "path": str(candidate),
                        "line": line_number,
                        "text": line,
                    }
                )
                if len(matches) >= max_results:
                    return {"matches": matches, "truncated": True}
    return {"matches": matches, "truncated": False}


class MemoryKernelService:
    """Bind existing implementations to one robot, corpus and memory version."""

    def __init__(
        self,
        *,
        config: MemoryKernelConfig,
        backend: FileSystemBackend,
        episode_store: AGFSBackend,
        milvus_client: Any,
        embedding_client: Any,
        preference_client: Any = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.episode_store = episode_store
        self.milvus_client = milvus_client
        self.embedding_client = embedding_client
        self._common = CommonTools(memory=backend)
        self._search = EpisodeSearchTool(
            robot=config.robot,
            memory_version=config.memory_version,
            embedding_client=embedding_client,
            milvus_client=milvus_client,
            episodes_dir=config.episodes_dir,
        )
        self.dsh_session_store = DshSessionStore(config.memory_root)
        self._dsh_search = DshSessionSearchTool(
            robot=config.robot,
            memory_version=config.memory_version,
            embedding_client=embedding_client,
            milvus_client=milvus_client,
            store=self.dsh_session_store,
        )
        self._preferences = PreferenceRecallTools(
            preference_client,
            user_id=config.operator_id,
            run_id=config.run_id,
        )

    @classmethod
    def from_config(cls, config: MemoryKernelConfig) -> MemoryKernelService:
        errors = startup_self_check(config)
        if errors:
            raise StartupCheckError(errors)
        root = config.memory_root
        writable = not config.read_only
        backend = FileSystemBackend(
            config.corpus_root,
            memory_access="inbox_write" if writable else "read_only",
        )
        store = AGFSBackend(
            root,
            memory_access="inbox_write" if writable else "read_only",
            record_episodes=writable,
            agfs_endpoint=config.agfs_endpoint or "http://127.0.0.1:1",
            robot=config.robot,
        )
        milvus = None
        try:
            milvus = MilvusClient(uri=config.resolved_milvus_uri)
            embedding = (
                EmbeddingClient(config.embedding_endpoint)
                if config.embedding_endpoint
                else None
            )
            preferences = create_session_memory_client(
                config.session_memory_endpoint
            )
            return cls(
                config=config,
                backend=backend,
                episode_store=store,
                milvus_client=milvus,
                embedding_client=embedding,
                preference_client=preferences,
            )
        except Exception:
            if milvus is not None:
                milvus.close()
            store.close()
            raise

    def close(self) -> None:
        try:
            self.milvus_client.close()
        finally:
            self.episode_store.close()

    def _memory_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        resolved = (
            candidate.expanduser().resolve()
            if candidate.is_absolute()
            else (self.backend.root / candidate).resolve()
        )
        if not resolved.is_relative_to(self.backend.root):
            raise PermissionError(f"path escapes robot memory: {path}")
        return resolved

    @staticmethod
    def _payload(result: ToolResult) -> dict[str, Any]:
        return result.to_dict()

    def memory_list_dir(self, path: str = "") -> dict[str, Any]:
        resolved = self._memory_path(path or self.backend.root)
        return self._payload(self._common.list_dir(str(resolved)))

    def memory_read_text_file(
        self, path: str, max_chars: int = 40000
    ) -> dict[str, Any]:
        resolved = self._memory_path(path)
        return self._payload(self._common.read_text_file(str(resolved), max_chars))

    def memory_grep(
        self, pattern: str, path: str = "", max_results: int = 100
    ) -> dict[str, Any]:
        return grep_memory(
            self.backend,
            pattern=pattern,
            path=self._memory_path(path or self.backend.root),
            max_results=max_results,
        )

    def _edge_search_result(self, result: dict[str, Any]) -> dict[str, Any]:
        if self.config.profile == "edge" and result.get("error"):
            result["semantic_search_available"] = False
            result["fallback"] = "memory_grep"
        return result

    def _search_fleet(self, **kwargs: Any) -> dict[str, Any]:
        if self.config.fleet_id is None:
            return {"error": "fleet_not_configured", "scope": "fleet"}
        query_text = kwargs.get("query_text")
        if not query_text:
            raise ValueError("fleet search requires query_text")
        if self.embedding_client is None:
            return self._edge_search_result(
                {
                    "error": "fleet_search_unavailable",
                    "detail": "embedding service is not configured",
                }
            )
        if self.config.profile == "edge":
            path = (
                self.config.memory_root
                / "_internal"
                / "fleet"
                / self.config.memory_version
                / "records.json"
            )
            if not path.is_file():
                return {"episodes": [], "scope": "fleet"}
            records = json.loads(path.read_text(encoding="utf-8"))
            outcome = kwargs.get("outcome")
            if outcome is not None:
                records = [record for record in records if record["outcome"] == outcome]
            vector = self._search._query_vector(query_text, kwargs.get("current_frame"))
            for record in records:
                record["score"] = FleetManager._similarity(vector, record.pop("vector"))
            records.sort(key=lambda record: record["score"], reverse=True)
            return {"episodes": records[: kwargs.get("top_k", 5)], "scope": "fleet"}
        manager = FleetManager(
            self.config.memory_dir,
            memory_version=self.config.memory_version,
            fleet_id=self.config.fleet_id,
            embedding_client=self.embedding_client,
        )
        try:
            return {
                "episodes": manager.search(
                    query_text, top_k=kwargs.get("top_k", 5)
                ),
                "scope": "fleet",
            }
        finally:
            manager.close()

    def search_episodes(self, **kwargs: Any) -> dict[str, Any]:
        scope = kwargs.pop("scope", "robot")
        if scope == "fleet":
            return self._edge_search_result(self._search_fleet(**kwargs))
        if scope == "local":
            if self.config.profile != "edge":
                return {"error": "local_scope_requires_edge", "scope": "local"}
        elif scope != "robot":
            raise ValueError(f"invalid episode search scope: {scope!r}")
        try:
            self.milvus_client.load_collection(
                collection_name=episode_collection_name(self.config.memory_version)
            )
        except Exception:
            pass
        return self._edge_search_result(
            self._payload(self._search.search_episodes(**kwargs))
        )

    def record_dsh_session(self, session: dict[str, Any]) -> dict[str, Any]:
        assert_episode_writable(self.config.memory_root, self.config.memory_version)
        record = DshSession.model_validate(session)
        if (
            record.robot != self.config.robot
            or record.memory_version != self.config.memory_version
        ):
            raise ValueError("DSH session robot or memory_version differs from server")
        uri = self.dsh_session_store.write(record)
        sink = MilvusDshSessionSink(
            self.embedding_client,
            client=self.milvus_client,
        )
        sink.upsert(record)
        return {
            "session_id": record.session_id,
            "turn": record.turn,
            "session_uri": uri,
        }

    def search_dsh_sessions(self, **kwargs: Any) -> dict[str, Any]:
        try:
            self.milvus_client.load_collection(
                collection_name=dsh_session_collection_name(
                    self.config.memory_version
                )
            )
        except Exception:
            pass
        return self._edge_search_result(
            self._payload(self._dsh_search.search_dsh_sessions(**kwargs))
        )

    def read_dsh_session(self, session_id: str, turn: int) -> dict[str, Any]:
        session = self.dsh_session_store.read(
            session_id=session_id,
            turn=turn,
            memory_version=self.config.memory_version,
        )
        if session.robot != self.config.robot:
            raise PermissionError("DSH session belongs to another robot")
        return {
            "session_uri": session.session_uri,
            "session": session.model_dump(mode="json"),
        }

    def recall_preferences(self, topic: str, top_k: int = 5) -> dict[str, Any]:
        return self._payload(self._preferences.recall_preferences(topic, top_k))

    def get_freeze_status(self) -> dict[str, Any]:
        path = (
            self.config.memory_root
            / "_internal"
            / "freeze"
            / f"{self.config.memory_version}.manifest.json"
        )
        result: dict[str, Any] = {
            "robot": self.config.robot,
            "memory_version": self.config.memory_version,
            "profile": self.config.profile,
            "embedding_configured": self.embedding_client is not None,
            "embedding_model": EMBEDDING_MODEL_ID,
            "collection": episode_collection_name(self.config.memory_version),
            "manifest_path": str(path),
            "frozen": path.is_file(),
            "manifest": None,
            "errors": [],
        }
        if path.is_file():
            result["manifest"] = json.loads(path.read_text(encoding="utf-8"))
            result["errors"] = check_freeze(
                robot=self.config.robot,
                version=self.config.memory_version,
                memory_dir=self.config.memory_dir,
                milvus_uri=self.config.milvus_uri,
            )
        return result

    def _index_episode(self, episode: Episode, uri: str) -> bool:
        if self.embedding_client is None:
            if self.config.profile == "edge":
                return True
            raise RuntimeError("embedding service is not configured")
        sink = MilvusEpisodeSink(
            self.embedding_client,
            memory_root=self.config.memory_root,
            milvus_uri=self.config.milvus_uri,
        )
        try:
            sink.upsert(episode, uri)
        except Exception:
            if self.config.profile == "full":
                raise
            return True
        finally:
            sink.close()
        return False

    def _edge_episode_result(
        self, episode: Episode, uri: str, *, embedding_pending: bool
    ) -> dict[str, Any]:
        outbox = append_episode_outbox(
            self.config.memory_root,
            episode,
            uri,
            embedding_pending=embedding_pending,
        )
        return {
            "episode_id": episode.episode_id,
            "episode_uri": uri,
            "embedding_pending": embedding_pending,
            "outbox_path": str(outbox),
        }

    def record_episode(self, **kwargs: Any) -> dict[str, Any]:
        assert_episode_writable(self.config.memory_root, self.config.memory_version)
        episode_payload = kwargs.pop("episode", None)
        if episode_payload is not None:
            episode = Episode.model_validate(episode_payload)
            if (
                episode.robot != self.config.robot
                or episode.memory_version != self.config.memory_version
            ):
                raise ValueError("episode robot or memory_version differs from server")
            uri = EpisodeWriter(self.episode_store).write(episode)
            embedding_pending = self._index_episode(episode, uri)
            if self.config.profile == "edge":
                return self._edge_episode_result(
                    episode, uri, embedding_pending=embedding_pending
                )
            return {"episode_id": episode.episode_id, "episode_uri": uri}
        uri = record_run_episode(
            self.episode_store,
            robot=self.config.robot,
            memory_version=self.config.memory_version,
            embedding_client=(
                None if self.config.profile == "edge" else self.embedding_client
            ),
            milvus_uri=self.config.milvus_uri,
            **kwargs,
        )
        if uri is None:
            return {"error": "episode_recording_failed"}
        if self.config.profile == "edge":
            episode_path = self.config.episodes_dir / self.config.memory_version / uri.rsplit("/", 1)[-1]
            episode = Episode.model_validate_json(episode_path.read_bytes())
            embedding_pending = self._index_episode(episode, uri)
            return self._edge_episode_result(
                episode, uri, embedding_pending=embedding_pending
            )
        return {"episode_uri": uri}

    def ingest_episode(self, episode: dict[str, Any]) -> dict[str, Any]:
        if self.config.profile != "full":
            raise RuntimeError("episode ingest is available only in the full profile")
        with ingest_lock(self.config.robot):
            return self.record_episode(episode=episode)

    def _fleet_manager(self) -> FleetManager:
        if self.config.profile != "full":
            raise RuntimeError("fleet promotion is available only in the full profile")
        if self.config.fleet_id is None:
            raise RuntimeError("fleet_id is not configured")
        if self.embedding_client is None:
            raise RuntimeError("fleet promotion requires embedding")
        return FleetManager(
            self.config.memory_dir,
            memory_version=self.config.memory_version,
            fleet_id=self.config.fleet_id,
            embedding_client=self.embedding_client,
        )

    def promote_fleet(self, task_family: str, threshold: float = 0.95) -> dict[str, Any]:
        manager = self._fleet_manager()
        try:
            return manager.promote(task_family, threshold=threshold)
        finally:
            manager.close()

    def demote_fleet(self, experience_id: str) -> dict[str, Any]:
        manager = self._fleet_manager()
        try:
            return manager.demote(experience_id)
        finally:
            manager.close()

    def freeze_fleet(self) -> dict[str, Any]:
        if self.config.profile != "full":
            raise RuntimeError("fleet freeze is available only in the full profile")
        if self.config.fleet_id is None:
            raise RuntimeError("fleet_id is not configured")
        path = freeze_fleet_version(
            self.config.memory_dir,
            memory_version=self.config.memory_version,
            fleet_id=self.config.fleet_id,
        )
        return {"manifest_path": str(path)}

    def merge_memory(
        self, *, cell_tag: str, run_state_dir: str, solved: bool
    ) -> dict[str, Any]:
        if self.config.profile == "edge":
            raise RuntimeError("edge profile cannot execute merge_memory")
        return self.backend.merge_memory(
            cell_tag=cell_tag,
            run_state_dir=run_state_dir,
            solved=solved,
        )

    def rebuild_index(self) -> dict[str, Any]:
        index = self.backend.rebuild_index()
        episode_count = rebuild_episode_index(
            episodes_dir=self.config.episodes_dir,
            memory_version=self.config.memory_version,
            embedding_client=self.embedding_client,
            memory_root=self.config.memory_root,
            milvus_uri=self.config.milvus_uri,
        )
        dsh_session_count = rebuild_dsh_session_index(
            store=self.dsh_session_store,
            memory_version=self.config.memory_version,
            embedding_client=self.embedding_client,
            memory_root=self.config.memory_root,
            milvus_uri=self.config.milvus_uri,
        )
        return {
            "memory_index": str(index) if index is not None else None,
            "episodes_rebuilt": episode_count,
            "dsh_sessions_rebuilt": dsh_session_count,
        }

    def freeze_version(
        self, *, corpus_dir: str | None = None, memory_repo: str | None = None
    ) -> dict[str, Any]:
        path = freeze_memory_version(
            robot=self.config.robot,
            version=self.config.memory_version,
            memory_dir=self.config.memory_dir,
            corpus_dir=corpus_dir,
            memory_repo=memory_repo,
            milvus_uri=self.config.milvus_uri,
        )
        return {"manifest_path": str(path), "status": self.get_freeze_status()}
