# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Exercise DSH session recording, semantic search, and read-back over MCP."""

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


def _payload(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    if result.content:
        return json.loads(result.content[0].text)
    raise RuntimeError("MCP tool returned no content")


async def _call(
    session: ClientSession, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    result = await session.call_tool(name, arguments)
    payload = _payload(result)
    if result.isError:
        raise RuntimeError(f"{name} failed: {payload}")
    return payload


async def run_smoke(url: str, token: str, reader_token: str | None) -> None:
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(
        headers=headers, trust_env=False, timeout=httpx.Timeout(300)
    ) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
            _,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                status = await _call(session, "get_freeze_status", {})
                session_id = f"dsh_smoke_{uuid.uuid4().hex}"
                summary = f"DSH session smoke {session_id}: preserve the deployment checklist"
                record = {
                    "session_id": session_id,
                    "turn": 0,
                    "robot": status["robot"],
                    "memory_version": status["memory_version"],
                    "embedding_model": status["embedding_model"],
                    "created_at": datetime.now(UTC).isoformat(),
                    "summary": summary,
                    "payload": {
                        "kind": "conversation",
                        "messages": [
                            {
                                "role": "assistant",
                                "content": "Check the MCP health before deployment",
                            }
                        ],
                        "nested": {"preserved": True},
                    },
                    "memory_ids": ["global_deployment"],
                }
                recorded = await _call(
                    session, "record_dsh_session", {"session": record}
                )
                assert recorded["session_uri"].endswith(
                    f"/{session_id}/0.json"
                ), recorded
                print(f"record_dsh_session: {recorded['session_uri']}")

                rebuilt = await _call(session, "rebuild_index", {})
                assert rebuilt["episodes_rebuilt"] == 0, rebuilt
                assert rebuilt["dsh_sessions_rebuilt"] >= 1, rebuilt
                print(
                    "rebuild_index: "
                    f"episodes={rebuilt['episodes_rebuilt']}, "
                    f"dsh_sessions={rebuilt['dsh_sessions_rebuilt']}"
                )

                found = await _call(
                    session,
                    "search_dsh_sessions",
                    {
                        "query_text": "preserve the deployment checklist",
                        "session_id": session_id,
                        "top_k": 1,
                    },
                )
                sessions = found.get("sessions") or []
                assert len(sessions) == 1, found
                assert sessions[0]["session_key"] == f"{session_id}:0", found
                assert sessions[0]["summary"] == summary, found
                assert "payload" not in sessions[0], found
                print(f"search_dsh_sessions: hit {sessions[0]['session_key']}")

                readback = await _call(
                    session,
                    "read_dsh_session",
                    {"session_id": session_id, "turn": 0},
                )
                assert readback["session"]["payload"] == record["payload"], readback
                print(f"read_dsh_session: {readback['session_uri']}")

    if reader_token is not None:
        headers = {"Authorization": f"Bearer {reader_token}"}
        async with httpx.AsyncClient(
            headers=headers, trust_env=False, timeout=httpx.Timeout(30)
        ) as http_client:
            async with streamable_http_client(url, http_client=http_client) as (
                read,
                write,
                _,
            ):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    denied = await _call(
                        session, "record_dsh_session", {"session": record}
                    )
                    assert denied == {"error": "admin_token_required"}, denied
                    print("reader record_dsh_session: admin_token_required")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/mcp")
    parser.add_argument("--token", required=True, help="Admin bearer token")
    parser.add_argument("--reader-token", default=None)
    args = parser.parse_args()
    try:
        asyncio.run(run_smoke(args.url, args.token, args.reader_token))
    except (AssertionError, KeyError, RuntimeError) as exc:
        print(f"DSH session smoke failed: {type(exc).__name__}: {exc}")
        return 1
    print("DSH session smoke: all assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
