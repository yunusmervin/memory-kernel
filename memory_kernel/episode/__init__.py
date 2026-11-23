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

"""Canonical multimodal episode records."""

from memory_kernel.episode.hook import record_episode
from memory_kernel.episode.model import Episode, EpisodeAssets, EpisodeStats
from memory_kernel.episode.writer import EpisodeStore, EpisodeWriter

__all__ = [
    "Episode",
    "EpisodeAssets",
    "EpisodeStats",
    "EpisodeStore",
    "EpisodeWriter",
    "record_episode",
]
