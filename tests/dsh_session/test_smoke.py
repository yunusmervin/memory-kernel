# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import shutil
import subprocess
import sys

from tests.mcp_server.test_mcp_server import REPO, TOKENS, RunningMcp, kernel  # noqa: F401


def test_dsh_session_smoke_script(kernel) -> None:  # noqa: F811
    shutil.rmtree(kernel.config.episodes_dir)
    with RunningMcp(kernel.service, tokens=TOKENS) as running:
        completed = subprocess.run(
            [
                sys.executable,
                str(REPO / "tools" / "dsh_session_smoke.py"),
                "--url",
                running.url,
                "--token",
                "admin-secret",
                "--reader-token",
                "reader-secret",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    for step in (
        "record_dsh_session:",
        "rebuild_index: episodes=0, dsh_sessions=1",
        "search_dsh_sessions: hit",
        "read_dsh_session:",
        "reader record_dsh_session: admin_token_required",
        "all assertions passed",
    ):
        assert step in completed.stdout
