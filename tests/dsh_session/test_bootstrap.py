# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_bootstrap_is_idempotent_with_runtime_files(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    env = os.environ.copy()
    env["MEMORY_CORPUS_ROOT"] = str(root)
    command = [sys.executable, str(REPO / "tools" / "bootstrap_dsh_corpus.py")]
    subprocess.run(command, cwd=REPO, env=env, check=True)
    (root / "MEMORY.md").write_text("generated index\n", encoding="utf-8")
    completed = subprocess.run(
        command,
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout == ""
    assert (root / "global" / "deployment.md").is_file()
    assert (root / "_internal" / "agfs" / "dsh-sessions").is_dir()
