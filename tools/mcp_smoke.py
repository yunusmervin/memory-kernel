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

"""Simulate a DSH client through the public streamable-HTTP MCP endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

UTC = timezone.utc
WRITE_TOOLS = {
    "record_episode",
    "record_dsh_session",
    "merge_memory",
    "rebuild_index",
    "freeze_version",
}


def _payload(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    if not result.content:
        raise RuntimeError("MCP tool returned no content")
    return json.loads(result.content[0].text)


async def _call(session: ClientSession, name: str, arguments: dict[str, Any]) -> dict:
    result = await session.call_tool(name, arguments)
    payload = _payload(result)
    if result.isError:
        raise RuntimeError(f"{name} failed: {payload}")
    return payload


async def run_smoke(
    *, url: str, token: str, expect_readonly: bool, expect_no_write_tools: bool
) -> None:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(headers=headers, trust_env=False) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
            _,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {tool.name for tool in (await session.list_tools()).tools}
                if expect_no_write_tools:
                    assert not tools & WRITE_TOOLS, f"unexpected write tools: {tools}"
                else:
                    assert WRITE_TOOLS <= tools, f"missing write tools: {tools}"
                print("list_tools:", ", ".join(sorted(tools)))
                if expect_no_write_tools:
                    return

                found = await _call(
                    session, "search_episodes", {"query_text": "memory", "top_k": 1}
                )
                episodes = found.get("episodes") or []
                assert episodes, f"search_episodes returned no fixture episode: {found}"
                episode = episodes[0]
                assert "first_frame" in episode["assets"]
                print("search_episodes:", episode["episode_id"])

                memory_ids = episode.get("memory_ids") or []
                assert memory_ids, "search result has no memory_ids for read-back"
                memory_id = memory_ids[0]
                directory = "task-family" if memory_id.startswith("task-family_") else "global"
                readback = await _call(
                    session,
                    "memory_read_text_file",
                    {"path": f"{directory}/{memory_id}.md"},
                )
                assert readback.get("content"), readback
                print("memory_read_text_file:", readback["path"])

                preferences = await _call(
                    session, "recall_preferences", {"topic": "memory", "top_k": 5}
                )
                assert "results" in preferences, preferences
                print("recall_preferences:", len(preferences["results"]), "result(s)")

                status = await _call(session, "get_freeze_status", {})
                episode_id = f"mcp_smoke_{uuid.uuid4().hex}"
                record = {
                    "episode_id": episode_id,
                    "cell_tag": episode_id,
                    "robot": episode["robot"],
                    "suite": episode["suite"],
                    "regime": episode["regime"],
                    "task_id": episode["task_id"],
                    "seed": episode["seed"],
                    "task_language": episode["task_language"],
                    "outcome": episode["outcome"],
                    "confidence": episode["confidence"],
                    "memory_ids": memory_ids,
                    "memory_version": status["memory_version"],
                    "embedding_model": status["embedding_model"],
                    "created_at": datetime.now(UTC).isoformat(),
                    "stats": {"elapsed_s": 0, "tool_calls": 0, "output_tokens": 0},
                    "assets": episode["assets"],
                }
                recorded = await _call(
                    session, "record_episode", {"episode": record}
                )
                if expect_readonly:
                    assert recorded == {"error": "read_only_mode"}, recorded
                    print("record_episode:", json.dumps(recorded, sort_keys=True))
                else:
                    assert recorded.get("episode_uri"), recorded
                    print("record_episode:", recorded["episode_uri"])


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/mcp")
    parser.add_argument("--token", default="")
    parser.add_argument("--expect-readonly", action="store_true")
    parser.add_argument("--expect-no-write-tools", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        asyncio.run(
            run_smoke(
                url=args.url,
                token=args.token,
                expect_readonly=args.expect_readonly,
                expect_no_write_tools=args.expect_no_write_tools,
            )
        )
    except (AssertionError, KeyError, RuntimeError, ValueError) as exc:
        print(f"mcp smoke failed: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
