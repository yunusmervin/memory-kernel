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

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pymilvus import MilvusClient

from memory_kernel.episode.milvus_sink import VECTOR_DIM, MilvusEpisodeSink
from memory_kernel.episode.model import Episode, EpisodeAssets
from memory_kernel.episode.writer import EpisodeWriter
from memory_kernel.mcp_server import (
    READ_TOOLS,
    WRITE_TOOLS,
    create_mcp_server,
    parse_token_config,
    validate_bind_host,
)
from memory_kernel.memory.agfs_backend import AGFSBackend
from memory_kernel.memory.manager import FileSystemBackend
from memory_kernel.service import (
    MemoryKernelConfig,
    MemoryKernelService,
    StartupCheckError,
    startup_self_check,
)
from memory_kernel.utils.config import EMBEDDING_MODEL_ID

UTC = timezone.utc
VERSION = "test_version"
TOKENS = {"reader": "reader-secret", "admin": "admin-secret"}
REPO = Path(__file__).resolve().parents[2]


class Encoder:
    def encode(self, text: str = "", image_uris: list[str] | None = None) -> dict:
        return {
            "vector": [1.0] + [0.0] * (VECTOR_DIM - 1),
            "model": EMBEDDING_MODEL_ID,
            "dim": VECTOR_DIM,
        }


class Preferences:
    def search(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["user_id"] == "operator"
        assert kwargs["run_id"] == "cell"
        return {"results": [{"memory": "Use concise reports"}]}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class RunningMcp:
    def __init__(self, service: MemoryKernelService, *, tokens, read_only=False):
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        app = create_mcp_server(
            service,
            tokens=tokens,
            read_only=read_only,
            port=self.port,
        ).streamable_http_app()
        self.server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=self.port,
                log_level="warning",
                access_log=False,
            )
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(500):
            if self.server.started:
                return self
            if not self.thread.is_alive():
                raise RuntimeError("MCP test server exited during startup")
            threading.Event().wait(0.01)
        raise TimeoutError("MCP test server did not start")

    def __exit__(self, *args):
        self.server.should_exit = True
        self.thread.join(5)
        assert not self.thread.is_alive()


@pytest.fixture
def kernel(tmp_path: Path):
    memory_dir = tmp_path / "memory"
    root = memory_dir / "libero"
    (root / "task-family").mkdir(parents=True)
    (root / "global").mkdir()
    (root / "task-family" / "task-family_libero10_swap_t2.md").write_text(
        "---\n"
        "scope: task-family\n"
        "suite: libero_10\n"
        "regime: swap\n"
        "task_id: 2\n"
        "task_language: pick up the black bowl\n"
        "confidence: verified\n"
        "evidence:\n"
        "  cells: [cell-a, cell-b, cell-c]\n"
        "---\n"
        "Use the black bowl and report concisely.\n",
        encoding="utf-8",
    )
    store = AGFSBackend(
        root,
        agfs_endpoint="http://127.0.0.1:1",
        robot="libero",
        record_episodes=True,
    )
    episode = Episode(
        episode_id="fixture-episode",
        cell_tag="cell-a",
        robot="libero",
        suite="libero_10",
        regime="swap",
        task_id=2,
        seed=0,
        task_language="pick up the black bowl",
        outcome="success",
        confidence="verified",
        memory_ids=["task-family_libero10_swap_t2"],
        memory_version=VERSION,
        embedding_model=EMBEDDING_MODEL_ID,
        created_at=datetime(2026, 11, 23, tzinfo=UTC),
        stats={"elapsed_s": 1, "tool_calls": 1, "output_tokens": 0},
        assets=EpisodeAssets(first_frame=store.put_frame(b"fixture-frame")),
    )
    uri = EpisodeWriter(store).write(episode)
    encoder = Encoder()
    sink = MilvusEpisodeSink(encoder, memory_root=root)
    sink.upsert(episode, uri)
    config = MemoryKernelConfig(
        memory_dir=memory_dir,
        robot="libero",
        memory_version=VERSION,
        operator_id="operator",
        run_id="cell",
    )
    service = MemoryKernelService(
        config=config,
        backend=FileSystemBackend(root, memory_access="inbox_write"),
        episode_store=store,
        milvus_client=sink.client,
        embedding_client=encoder,
        preference_client=Preferences(),
    )
    try:
        yield SimpleNamespace(service=service, episode=episode, config=config)
    finally:
        service.close()


async def _call(url: str, token: str, name: str, arguments: dict[str, Any]):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(headers=headers, trust_env=False) as client:
        async with streamable_http_client(url, http_client=client) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(name, arguments)


def _payload(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    return json.loads(result.content[0].text)


def test_registration_is_complete_and_typed(kernel) -> None:
    unauthenticated = create_mcp_server(kernel.service)
    tools = asyncio.run(unauthenticated.list_tools())
    assert {tool.name for tool in tools} == READ_TOOLS
    assert all(tool.annotations.readOnlyHint for tool in tools)

    authenticated = create_mcp_server(kernel.service, tokens=TOKENS, port=0)
    tools = asyncio.run(authenticated.list_tools())
    assert {tool.name for tool in tools} == READ_TOOLS | WRITE_TOOLS
    assert all(
        tool.annotations.readOnlyHint is (tool.name in READ_TOOLS) for tool in tools
    )


def test_token_configuration_is_strict_and_fail_closed() -> None:
    assert parse_token_config(None) == {}
    assert parse_token_config("reader:r,admin:a") == {"reader": "r", "admin": "a"}
    for value in ("reader:r", "admin:a", "reader:r,admin:a,other:o", "reader:r,admin:r"):
        with pytest.raises(ValueError):
            parse_token_config(value)
    with pytest.raises(ValueError, match="127.0.0.1"):
        validate_bind_host("0.0.0.0", {})
    with pytest.raises(ValueError, match="memory_version"):
        MemoryKernelConfig(memory_version="../other")


def test_http_bearer_auth_and_admin_classification(kernel) -> None:
    with RunningMcp(kernel.service, tokens=TOKENS) as running:
        for token in ("", "wrong"):
            with pytest.raises(BaseException) as caught:
                asyncio.run(_call(running.url, token, "get_freeze_status", {}))
            assert "401 Unauthorized" in repr(caught.value)
        reader = asyncio.run(
            _call(running.url, "reader-secret", "merge_memory", {
                "cell_tag": "cell",
                "run_state_dir": "unused",
                "solved": False,
            })
        )
        assert _payload(reader) == {"error": "admin_token_required"}
        status = asyncio.run(
            _call(running.url, "reader-secret", "get_freeze_status", {})
        )
        assert _payload(status)["memory_version"] == VERSION


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("record_episode", {}),
        ("merge_memory", {"cell_tag": "c", "run_state_dir": "r", "solved": False}),
        ("rebuild_index", {}),
        ("freeze_version", {}),
    ],
)
def test_read_only_rejects_every_write(kernel, name, arguments) -> None:
    with RunningMcp(kernel.service, tokens=TOKENS, read_only=True) as running:
        result = asyncio.run(_call(running.url, "admin-secret", name, arguments))
        assert _payload(result) == {"error": "read_only_mode"}


def test_no_token_server_hides_writes(kernel) -> None:
    with RunningMcp(kernel.service, tokens={}, read_only=True) as running:
        completed = subprocess.run(
            [
                sys.executable,
                str(REPO / "tools" / "mcp_smoke.py"),
                "--url",
                running.url,
                "--expect-no-write-tools",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert not WRITE_TOOLS.intersection(completed.stdout.splitlines()[0])


def test_smoke_script_full_and_read_only_chain(kernel) -> None:
    for read_only in (False, True):
        with RunningMcp(kernel.service, tokens=TOKENS, read_only=read_only) as running:
            command = [
                sys.executable,
                str(REPO / "tools" / "mcp_smoke.py"),
                "--url",
                running.url,
                "--token",
                "admin-secret",
            ]
            if read_only:
                command.append("--expect-readonly")
            completed = subprocess.run(
                command, cwd=REPO, capture_output=True, text=True, timeout=60
            )
            assert completed.returncode == 0, completed.stdout + completed.stderr
            for step in (
                "list_tools:",
                "search_episodes:",
                "memory_read_text_file:",
                "recall_preferences:",
                "record_episode:",
            ):
                assert step in completed.stdout
            if read_only:
                assert '{"error": "read_only_mode"}' in completed.stdout


def test_startup_checks_report_all_missing_resources(tmp_path: Path) -> None:
    config = MemoryKernelConfig(memory_dir=tmp_path / "memory")
    errors = startup_self_check(config)
    assert any("LocalFS root" in error for error in errors)
    assert any("Milvus" in error for error in errors)
    with pytest.raises(StartupCheckError) as caught:
        MemoryKernelService.from_config(config)
    assert caught.value.errors == errors


def test_startup_checks_parse_every_freeze_manifest(tmp_path: Path) -> None:
    root = tmp_path / "memory" / "libero"
    freeze = root / "_internal" / "freeze"
    freeze.mkdir(parents=True)
    (freeze / "broken.manifest.json").write_text("not-json", encoding="utf-8")
    (root / ".milvus").mkdir()
    client = MilvusClient(uri=str(root / ".milvus" / "episodes.db"))
    client.create_collection(collection_name="startup_check", dimension=2)
    client.close()
    config = MemoryKernelConfig(memory_dir=tmp_path / "memory")

    errors = startup_self_check(config)
    assert len(errors) == 1
    assert "broken.manifest.json" in errors[0]
    (freeze / "broken.manifest.json").write_text("{}", encoding="utf-8")
    assert startup_self_check(config) == []


def test_search_loads_released_collection(kernel) -> None:
    kernel.service.milvus_client.release_collection(
        collection_name="episodes__test_version"
    )
    result = kernel.service.search_episodes(query_text="black bowl", top_k=1)
    assert result["episodes"][0]["episode_id"] == "fixture-episode"


def test_memory_paths_and_grep_stay_inside_robot(kernel, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        kernel.service.memory_read_text_file(str(outside))
    with pytest.raises(PermissionError):
        kernel.service.memory_grep("secret", str(tmp_path))

    (kernel.config.memory_root / "task-family" / "escape.md").symlink_to(outside)
    assert kernel.service.memory_grep("secret")["matches"] == []

    result = kernel.service.memory_grep("black bowl")
    assert result["matches"][0]["path"].endswith(
        "task-family/task-family_libero10_swap_t2.md"
    )
    read = kernel.service.memory_read_text_file(
        "task-family/task-family_libero10_swap_t2.md"
    )
    assert "Use the black bowl" in read["content"]
