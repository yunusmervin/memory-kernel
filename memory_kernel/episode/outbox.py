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

"""Append-only episode references for upload from an edge memory instance."""

from __future__ import annotations

import json
from datetime import timezone
from pathlib import Path

from memory_kernel.episode.model import Episode

UTC = timezone.utc


def append_episode_outbox(
    memory_root: Path,
    episode: Episode,
    episode_uri: str,
    *,
    embedding_pending: bool,
) -> Path:
    root = memory_root.resolve()
    created_at = episode.created_at.astimezone(UTC)
    outbox = root / "_internal" / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{created_at.date().isoformat()}.jsonl"
    frame_uris = [
        episode.assets.first_frame,
        *episode.assets.failure_frames,
        *episode.assets.seg_overlays,
    ]
    if episode.assets.success_frame is not None:
        frame_uris.append(episode.assets.success_frame)
    payload = {
        "episode_id": episode.episode_id,
        "cell_tag": episode.cell_tag,
        "frame_uris": frame_uris,
        "created_at": created_at.isoformat(),
        "episode_uri": episode_uri,
        "embedding_pending": embedding_pending,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path
