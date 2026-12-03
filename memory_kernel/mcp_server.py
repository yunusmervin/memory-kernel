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

"""FastMCP thin shell for memory retrieval and administrative writes."""

from __future__ import annotations

import argparse
import hmac
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from memory_kernel import __version__
from memory_kernel.service import (
    MemoryKernelConfig,
    MemoryKernelService,
    StartupCheckError,
)

logger = logging.getLogger("memory_kernel.mcp")
READ_TOOLS = {
    "memory_list_dir",
    "memory_read_text_file",
    "memory_grep",
    "search_episodes",
    "search_dsh_sessions",
    "read_dsh_session",
    "recall_preferences",
    "get_freeze_status",
}
WRITE_TOOLS = {
    "record_episode",
    "ingest_episode",
    "promote_fleet",
    "demote_fleet",
    "freeze_fleet",
    "record_dsh_session",
    "merge_memory",
    "rebuild_index",
    "freeze_version",
}
READ_ONLY = ToolAnnotations(readOnlyHint=True)
ADMIN_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=True)


class StaticTokenVerifier:
    """Verify the two statically configured bearer tokens without logging them."""

    def __init__(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)

    async def verify_token(self, token: str) -> AccessToken | None:
        for role, expected in self._tokens.items():
            if hmac.compare_digest(token, expected):
                return AccessToken(
                    token=token,
                    client_id=f"memory-mcp-{role}",
                    scopes=["reader", "admin"] if role == "admin" else ["reader"],
                )
        return None


def parse_token_config(value: str | None) -> dict[str, str]:
    """Parse ``reader:...,admin:...`` and reject partial or ambiguous policies."""
    if not value:
        return {}
    tokens: dict[str, str] = {}
    for item in value.split(","):
        role, separator, token = item.partition(":")
        if not separator or role not in {"reader", "admin"} or not token:
            raise ValueError("MEMORY_MCP_TOKENS must use reader:...,admin:...")
        if role in tokens:
            raise ValueError(f"duplicate MEMORY_MCP_TOKENS role: {role}")
        tokens[role] = token
    if set(tokens) != {"reader", "admin"}:
        raise ValueError("MEMORY_MCP_TOKENS requires both reader and admin tokens")
    if tokens["reader"] == tokens["admin"]:
        raise ValueError("reader and admin tokens must differ")
    return tokens


def read_only_from_env() -> bool:
    return os.environ.get("MEMORY_MCP_READ_ONLY", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def validate_bind_host(
    host: str, tokens: dict[str, str], *, profile: str = "full"
) -> None:
    """Fail closed rather than exposing an unauthenticated or remote edge listener."""
    if not tokens and host != "127.0.0.1":
        raise ValueError("without MEMORY_MCP_TOKENS, --host must be 127.0.0.1")
    if profile == "edge" and host != "127.0.0.1":
        raise ValueError("edge profile requires --host 127.0.0.1 for loopback MCP")


def _admin_error() -> dict[str, str] | None:
    token = get_access_token()
    if token is None or "admin" not in token.scopes:
        return {"error": "admin_token_required"}
    return None


def create_mcp_server(
    service: MemoryKernelService,
    *,
    tokens: dict[str, str] | None = None,
    read_only: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> FastMCP:
    """Register the exact §5.9 tool surface and delegate every operation."""
    tokens = tokens or {}
    validate_bind_host(host, tokens, profile=service.config.profile)
    auth = None
    verifier = None
    if tokens:
        auth = AuthSettings(
            issuer_url=f"http://{host}:{port}",
            resource_server_url=f"http://{host}:{port}",
            required_scopes=["reader"],
            validate_token_resource=False,
        )
        verifier = StaticTokenVerifier(tokens)
    mcp = FastMCP(
        "memory-kernel",
        instructions=(
            "Read canonical memory and derived episode indexes. Administrative "
            "tools require the admin bearer token and never return image bytes."
        ),
        host=host,
        port=port,
        streamable_http_path="/mcp",
        json_response=True,
        token_verifier=verifier,
        auth=auth,
    )
    mcp._mcp_server.version = __version__

    @mcp.tool(name="memory_list_dir", annotations=READ_ONLY)
    def memory_list_dir(path: str = "") -> dict[str, Any]:
        """List one non-recursive directory inside this robot's canonical corpus."""
        return service.memory_list_dir(path)

    @mcp.tool(name="memory_read_text_file", annotations=READ_ONLY)
    def memory_read_text_file(
        path: str,
        max_chars: Annotated[int, Field(strict=True, ge=1, le=1000000)] = 40000,
    ) -> dict[str, Any]:
        """Read canonical text and register the mandatory memory read audit."""
        return service.memory_read_text_file(path, max_chars)

    @mcp.tool(name="memory_grep", annotations=READ_ONLY)
    def memory_grep(
        pattern: str,
        path: str = "",
        max_results: Annotated[int, Field(strict=True, ge=1, le=1000)] = 100,
    ) -> dict[str, Any]:
        """Search canonical Markdown and JSON text with a Python regular expression."""
        return service.memory_grep(pattern, path, max_results)

    @mcp.tool(name="search_episodes", annotations=READ_ONLY)
    def search_episodes(
        query_text: str | None = None,
        current_frame: str | None = None,
        suite: str | None = None,
        regime: str | None = None,
        outcome: str | None = None,
        scope: Literal["local", "robot", "fleet"] = "robot",
        top_k: Annotated[int, Field(strict=True, ge=1, le=100)] = 5,
    ) -> dict[str, Any]:
        """Return episode summaries, asset URIs and linked memory IDs, never images."""
        return service.search_episodes(
            query_text=query_text,
            current_frame=current_frame,
            suite=suite,
            regime=regime,
            outcome=outcome,
            scope=scope,
            top_k=top_k,
        )

    @mcp.tool(name="search_dsh_sessions", annotations=READ_ONLY)
    def search_dsh_sessions(
        query_text: str,
        session_id: str | None = None,
        top_k: Annotated[int, Field(strict=True, ge=1, le=100)] = 5,
    ) -> dict[str, Any]:
        """Return DSH session summaries and URIs, never the full payload."""
        return service.search_dsh_sessions(
            query_text=query_text, session_id=session_id, top_k=top_k
        )

    @mcp.tool(name="read_dsh_session", annotations=READ_ONLY)
    def read_dsh_session(session_id: str, turn: int) -> dict[str, Any]:
        """Read one canonical DSH session JSON by session ID and turn."""
        return service.read_dsh_session(session_id=session_id, turn=turn)

    @mcp.tool(name="recall_preferences", annotations=READ_ONLY)
    def recall_preferences(
        topic: str,
        top_k: Annotated[int, Field(strict=True, ge=1, le=100)] = 5,
    ) -> dict[str, Any]:
        """Recall preferences for the configured operator and cell scope."""
        return service.recall_preferences(topic, top_k)

    @mcp.tool(name="get_freeze_status", annotations=READ_ONLY)
    def get_freeze_status() -> dict[str, Any]:
        """Return the selected version's freeze manifest and three-component status."""
        return service.get_freeze_status()

    if tokens:

        @mcp.tool(name="record_episode", annotations=ADMIN_WRITE)
        def record_episode(
            episode: dict[str, Any] | None = None,
            run_state_dir: str | None = None,
            cell_tag: str | None = None,
            task_desc: dict[str, Any] | None = None,
            finish_result: dict[str, Any] | None = None,
            stats: dict[str, Any] | None = None,
            elapsed_s: Annotated[float, Field(ge=0)] = 0,
            environment_success: bool | None = None,
            created_at: datetime | None = None,
        ) -> dict[str, Any]:
            """Record one full Episode JSON or extract one existing run-state directory."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            if episode is not None:
                return service.record_episode(episode=episode)
            if run_state_dir is None or cell_tag is None or task_desc is None:
                raise ValueError(
                    "record_episode requires episode or run_state_dir, cell_tag and task_desc"
                )
            return service.record_episode(
                run_state_dir=run_state_dir,
                cell_tag=cell_tag,
                task_desc=task_desc,
                finish_result=finish_result,
                stats=stats,
                elapsed_s=elapsed_s,
                environment_success=environment_success,
                created_at=created_at,
            )

        @mcp.tool(name="ingest_episode", annotations=ADMIN_WRITE)
        def ingest_episode(episode: dict[str, Any]) -> dict[str, Any]:
            """Ingest one outbox Episode under the current robot's arbitration lock."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.ingest_episode(episode=episode)

        @mcp.tool(name="promote_fleet", annotations=ADMIN_WRITE)
        def promote_fleet(
            task_family: str,
            threshold: Annotated[float, Field(ge=0, le=1)] = 0.95,
        ) -> dict[str, Any]:
            """Promote independently reproduced compatible robot experience."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.promote_fleet(task_family, threshold=threshold)

        @mcp.tool(name="demote_fleet", annotations=ADMIN_WRITE)
        def demote_fleet(experience_id: str) -> dict[str, Any]:
            """Remove one fleet record and append its audit event."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.demote_fleet(experience_id)

        @mcp.tool(name="freeze_fleet", annotations=ADMIN_WRITE)
        def freeze_fleet() -> dict[str, Any]:
            """Freeze every robot partition and the fleet collection together."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.freeze_fleet()

        @mcp.tool(name="record_dsh_session", annotations=ADMIN_WRITE)
        def record_dsh_session(session: dict[str, Any]) -> dict[str, Any]:
            """Record one canonical DSH session JSON and its derived vector."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.record_dsh_session(session)

        @mcp.tool(name="merge_memory", annotations=ADMIN_WRITE)
        def merge_memory(
            cell_tag: str, run_state_dir: str, solved: bool
        ) -> dict[str, Any]:
            """Run the existing canonical merge transaction for one cell."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.merge_memory(
                cell_tag=cell_tag, run_state_dir=run_state_dir, solved=solved
            )

        @mcp.tool(name="rebuild_index", annotations=ADMIN_WRITE)
        def rebuild_index() -> dict[str, Any]:
            """Rebuild canonical indexes and both derived session collections."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.rebuild_index()

        @mcp.tool(name="freeze_version", annotations=ADMIN_WRITE)
        def freeze_version(
            corpus_dir: str | None = None, memory_repo: str | None = None
        ) -> dict[str, Any]:
            """Freeze canonical corpus, Milvus collection and AGFS episode prefix."""
            if read_only:
                return {"error": "read_only_mode"}
            if error := _admin_error():
                return error
            return service.freeze_version(
                corpus_dir=corpus_dir, memory_repo=memory_repo
            )

    return mcp


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Memory Kernel MCP server")
    parser.add_argument(
        "--profile",
        choices=("full", "edge"),
        default=os.environ.get("MEMORY_PROFILE", "full"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--stdio", action="store_true", help="Use local stdio transport")
    parser.add_argument(
        "--memory-dir",
        type=Path,
        default=Path(os.environ.get("MEMORY_MCP_MEMORY_DIR", "memory")),
    )
    parser.add_argument(
        "--robot",
        default=os.environ.get(
            "MEMORY_MCP_ROBOT", os.environ.get("RPENT_ROBOT", "libero")
        ),
    )
    parser.add_argument(
        "--memory-version",
        default=os.environ.get("MEMORY_MCP_VERSION", "unversioned"),
    )
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument(
        "--milvus-uri", default=os.environ.get("MEMORY_MCP_MILVUS_URI")
    )
    parser.add_argument(
        "--embedding-endpoint",
        default=os.environ.get(
            "MEMORY_MCP_EMBEDDING_ENDPOINT", os.environ.get("EMBEDDING_ENDPOINT")
        ),
    )
    parser.add_argument(
        "--session-memory-endpoint",
        default=os.environ.get("SESSION_MEMORY_ENDPOINT"),
    )
    parser.add_argument(
        "--operator-id",
        default=os.environ.get("MEMORY_MCP_OPERATOR", "default_operator"),
    )
    parser.add_argument(
        "--run-id", default=os.environ.get("MEMORY_MCP_RUN_ID", "memory_mcp")
    )
    parser.add_argument("--fleet-id", default=os.environ.get("MEMORY_FLEET_ID"))
    parser.add_argument(
        "--agfs-endpoint", default=os.environ.get("AGFS_ENDPOINT")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    try:
        tokens = parse_token_config(os.environ.get("MEMORY_MCP_TOKENS"))
        if not args.stdio:
            validate_bind_host(args.host, tokens, profile=args.profile)
        if not 0 <= args.port <= 65535:
            raise ValueError("--port must be between 0 and 65535")
        read_only = read_only_from_env() or not tokens
        config = MemoryKernelConfig(
            memory_dir=args.memory_dir,
            robot=args.robot,
            memory_version=args.memory_version,
            corpus_dir=args.corpus_dir,
            milvus_uri=args.milvus_uri,
            embedding_endpoint=args.embedding_endpoint,
            session_memory_endpoint=args.session_memory_endpoint,
            operator_id=args.operator_id,
            run_id=args.run_id,
            agfs_endpoint=args.agfs_endpoint,
            read_only=read_only,
            profile=args.profile,
            fleet_id=args.fleet_id,
        )
        service = MemoryKernelService.from_config(config)
    except (ValueError, StartupCheckError) as exc:
        logger.error("%s", exc)
        return 1
    try:
        server = create_mcp_server(
            service,
            tokens=tokens,
            read_only=read_only,
            host=args.host,
            port=args.port,
        )
        server.run(transport="stdio" if args.stdio else "streamable-http")
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
