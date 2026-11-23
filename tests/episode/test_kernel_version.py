# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import json

from memory_kernel import __version__
from memory_kernel.memory.freeze import freeze_memory_version
from tests.episode.test_freeze import snapshot  # noqa: F401


def test_freeze_manifest_pins_kernel_version(snapshot) -> None:  # noqa: F811
    path = freeze_memory_version(**snapshot.kwargs)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["kernel_version"] == __version__
