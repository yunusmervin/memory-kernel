# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Recoverable outbox adapters and upload offsets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from memory_kernel.episode.model import Episode
from memory_kernel.episode.writer import EpisodeWriter

_FRAME_PREFIX = "agfs://frames/"


@dataclass(frozen=True)
class OutgoingEpisode:
    episode: Episode
    frames: dict[str, bytes]
    source: str
    line: int


class Ingestor(Protocol):
    def __call__(self, outgoing: OutgoingEpisode) -> None: ...


def _frame_uris(episode: Episode) -> list[str]:
    uris = [
        episode.assets.first_frame,
        *episode.assets.failure_frames,
        *episode.assets.seg_overlays,
    ]
    if episode.assets.success_frame is not None:
        uris.append(episode.assets.success_frame)
    return list(dict.fromkeys(uris))


def _frame_bytes(memory_root: Path, uri: str) -> bytes:
    if not uri.startswith(_FRAME_PREFIX):
        raise ValueError(f"unsupported frame URI: {uri!r}")
    root = (memory_root / "_internal" / "agfs" / "frames").resolve()
    path = (root / uri.removeprefix(_FRAME_PREFIX)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"frame URI escapes memory root: {uri!r}")
    return path.read_bytes()


class _SingleRunStore:
    def __init__(self, memory_version: str) -> None:
        self.memory_version = memory_version
        self.frames: dict[str, bytes] = {}

    def put_frame(self, png_bytes: bytes) -> str:
        digest = hashlib.sha256(png_bytes).hexdigest()
        uri = f"agfs://frames/sha256/{digest[:2]}/{digest[2:4]}/{digest}.png"
        self.frames[uri] = png_bytes
        return uri

    def put_episode(
        self, *, memory_version: str, episode_id: str, payload: bytes
    ) -> str:
        if memory_version != self.memory_version:
            raise ValueError("outbox memory_version differs from its Episode")
        return f"agfs://episodes/{memory_version}/{episode_id}.json"


def _from_jsonl(
    memory_root: Path, path: Path, line: int, value: dict[str, Any]
) -> OutgoingEpisode:
    episode_id = value["episode_id"]
    memory_version = value.get("memory_version")
    if memory_version is None:
        episode_path = next(
            (path for path in (memory_root / "_internal" / "agfs" / "episodes").glob(
                f"*/{episode_id}.json"
            )),
            None,
        )
        if episode_path is None:
            raise FileNotFoundError(f"canonical Episode is missing for {episode_id}")
    else:
        episode_path = (
            memory_root
            / "_internal"
            / "agfs"
            / "episodes"
            / memory_version
            / f"{episode_id}.json"
        )
    episode = Episode.model_validate_json(episode_path.read_bytes())
    if episode.episode_id != episode_id or episode.robot != memory_root.name:
        raise ValueError(f"outbox Episode identity mismatch: {episode_id}")
    return OutgoingEpisode(
        episode=episode,
        frames={uri: _frame_bytes(memory_root, uri) for uri in _frame_uris(episode)},
        source=path.name,
        line=line,
    )


def _from_single_json(
    memory_root: Path, path: Path, value: dict[str, Any]
) -> OutgoingEpisode:
    if value.get("tool") != "record_episode":
        raise ValueError(f"unsupported outbox tool in {path.name}")
    arguments = value["arguments"]
    memory_version = value["memory_version"]
    store = _SingleRunStore(memory_version)
    episode, _ = EpisodeWriter(store).write_from_run(
        run_state_dir=arguments["run_state_dir"],
        cell_tag=arguments["cell_tag"],
        robot=memory_root.name,
        task_desc=arguments["task_desc"],
        outcome=(
            "aborted"
            if (arguments.get("finish_result") or {}).get("operator_aborted")
            else (
                "success"
                if arguments.get("environment_success") is True
                or (arguments.get("finish_result") or {}).get("status") == "success"
                else "failure"
            )
        ),
        stats=arguments.get("stats") or {},
        elapsed_s=arguments.get("elapsed_s", 0),
        memory_version=memory_version,
        created_at=(
            datetime.fromisoformat(arguments["created_at"])
            if arguments.get("created_at")
            else None
        ),
    )
    return OutgoingEpisode(
        episode=episode,
        frames=store.frames,
        source=path.name,
        line=1,
    )


def pending_episodes(memory_root: Path) -> list[OutgoingEpisode]:
    outbox = memory_root / "_internal" / "outbox"
    pending: list[OutgoingEpisode] = []
    if not outbox.is_dir():
        return pending
    for path in sorted(outbox.iterdir(), key=lambda item: item.name):
        if path.name.startswith(".") or not path.is_file():
            continue
        if path.suffix == ".jsonl":
            for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if text.strip():
                    pending.append(_from_jsonl(memory_root, path, line, json.loads(text)))
        elif path.suffix == ".json":
            pending.append(_from_single_json(memory_root, path, json.loads(path.read_text())))
    return pending


def _read_offset(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"jsonl": {}, "json": []}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value.get("jsonl"), dict) or not isinstance(value.get("json"), list):
        raise ValueError(f"invalid outbox offset: {path}")
    return value


def _write_offset(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".offset-", suffix=".tmp")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def upload_outbox(
    memory_root: Path,
    ingestor: Ingestor,
    *,
    offset_path: Path | None = None,
) -> dict[str, Any]:
    outbox = memory_root / "_internal" / "outbox"
    offset_path = offset_path or outbox / ".offset"
    offset = _read_offset(offset_path)
    uploaded = 0
    candidates = [
        outgoing
        for outgoing in pending_episodes(memory_root)
        if outgoing.source not in offset["json"]
        and (
            not outgoing.source.endswith(".jsonl")
            or outgoing.line > int(offset["jsonl"].get(outgoing.source, 0))
        )
    ]
    for outgoing in candidates:
        try:
            ingestor(outgoing)
        except Exception as exc:
            return {
                "uploaded": uploaded,
                "pending": len(candidates) - uploaded,
                "error": f"{type(exc).__name__}: {exc}",
                "source": outgoing.source,
                "line": outgoing.line,
            }
        uploaded += 1
        if outgoing.source.endswith(".jsonl"):
            offset["jsonl"][outgoing.source] = outgoing.line
        else:
            offset["json"].append(outgoing.source)
            offset["json"].sort()
        _write_offset(offset_path, offset)
    return {"uploaded": uploaded, "pending": len(candidates) - uploaded, "error": None}


class McpIngestor:
    def __init__(self, *, url: str, token: str, agfs_endpoint: str) -> None:
        self.url = url
        self.token = token
        self.agfs_endpoint = agfs_endpoint.rstrip("/")

    def _ensure_frame(self, uri: str, content: bytes) -> None:
        if not uri.startswith(_FRAME_PREFIX):
            raise ValueError(f"unsupported frame URI: {uri!r}")
        digest = hashlib.sha256(content).hexdigest()
        if not uri.endswith(f"{digest}.png"):
            raise ValueError(f"frame content does not match URI: {uri!r}")
        relative = uri.removeprefix(_FRAME_PREFIX)
        query = urllib.parse.urlencode({"path": f"/frames/{relative}"})
        url = f"{self.agfs_endpoint}/api/v1/files?{query}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(url, timeout=30) as response:
                if response.status == 200:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code not in {404, 500}:
                raise
        parts = relative.split("/")[:-1]
        for index in range(1, len(parts) + 1):
            directory = "/frames/" + "/".join(parts[:index])
            query = urllib.parse.urlencode({"path": directory})
            request = urllib.request.Request(
                f"{self.agfs_endpoint}/api/v1/directories?{query}",
                data=b"",
                method="POST",
            )
            try:
                with opener.open(request, timeout=30) as response:
                    if response.status not in {200, 201, 204}:
                        raise RuntimeError(
                            f"AGFS directory creation failed with HTTP {response.status}"
                        )
            except urllib.error.HTTPError as exc:
                if exc.code != 409:
                    raise
        request = urllib.request.Request(
            url,
            data=content,
            headers={"Content-Type": "application/octet-stream"},
            method="PUT",
        )
        with opener.open(request, timeout=60) as response:
            if response.status not in {200, 201, 204}:
                raise RuntimeError(f"frame upload failed with HTTP {response.status}")

    def __call__(self, outgoing: OutgoingEpisode) -> None:
        for uri, content in outgoing.frames.items():
            self._ensure_frame(uri, content)
        asyncio.run(self._ingest(outgoing.episode))

    async def _ingest(self, episode: Episode) -> None:
        headers = {"Authorization": f"Bearer {self.token}"}
        async with httpx.AsyncClient(
            headers=headers, trust_env=False, timeout=httpx.Timeout(300)
        ) as client:
            async with streamable_http_client(self.url, http_client=client) as (
                read,
                write,
                _,
            ):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(
                        "ingest_episode", {"episode": episode.model_dump(mode="json")}
                    )
                    if result.isError:
                        raise RuntimeError(result.content)
                    payload = result.structuredContent or {}
                    if payload.get("error"):
                        raise RuntimeError(payload)
