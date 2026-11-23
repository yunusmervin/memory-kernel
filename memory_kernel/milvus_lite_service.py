# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Health and volume initialization sidecar for the default Milvus Lite stack."""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from milvus_lite.server_manager import server_manager_instance
from pymilvus import MilvusClient


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"status": "ok", "database": self.server.database}).encode()  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], database: Path) -> None:
        self.database = str(database)
        super().__init__(address, _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=19530)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.environ.get("MEMORY_MCP_MILVUS_URI", "/data/milvus/episodes.db")),
    )
    args = parser.parse_args()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(uri=str(args.database))
    client.close()
    server_manager_instance.release_server(str(args.database))
    _Server((args.host, args.port), args.database).serve_forever()


if __name__ == "__main__":
    main()
