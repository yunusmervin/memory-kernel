# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

import os
import subprocess
from pathlib import Path

root = Path(os.environ.get("MEMORY_CORPUS_ROOT", "/data/corpus/dsh"))
for relative in (
    "task-family",
    "global",
    "_internal/agfs/frames",
    "_internal/agfs/episodes",
    "_internal/agfs/dsh-sessions",
    "_internal/agfs/lake",
):
    (root / relative).mkdir(parents=True, exist_ok=True)
marker = root / "global/deployment.md"
if not marker.exists():
    marker.write_text(
        "---\nscope: global\nconfidence: verified\n---\n"
        "DSH session memory deployment for prod-v1.\n",
        encoding="utf-8",
    )
subprocess.run(["git", "init", "-q", str(root)], check=True)
subprocess.run(["git", "-C", str(root), "add", "task-family", "global"], check=True)
if subprocess.run(
    ["git", "-C", str(root), "diff", "--cached", "--quiet"]
).returncode == 1:
    subprocess.run(
        [
            "git", "-C", str(root),
            "-c", "user.name=DSH Memory",
            "-c", "user.email=dsh-memory@example.invalid",
            "commit", "-qm", "Initialize DSH memory corpus",
        ],
        check=True,
    )
