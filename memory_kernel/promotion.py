# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""DSH-only fleet promotion, demotion and versioned fleet retrieval."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from pymilvus import DataType, MilvusClient

from memory_kernel.episode.milvus_sink import VECTOR_DIM, EpisodeEncoder
from memory_kernel.episode.model import Episode

UTC = timezone.utc


def fleet_collection_name(memory_version: str) -> str:
    return f"fleet__{memory_version.replace('-', '_')}"


class FleetExperience(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experience_id: str
    fleet_id: str
    embodiment_id: str
    task_family: str
    source_robots: list[str]
    episode_uri: str
    task_language: str
    memory_ids: list[str]
    assets: dict[str, Any]
    outcome: str
    created_at: datetime


class FleetManager:
    def __init__(
        self,
        memory_dir: Path,
        *,
        memory_version: str,
        fleet_id: str,
        embedding_client: EpisodeEncoder,
        milvus_uri: str | None = None,
    ) -> None:
        self.memory_dir = memory_dir.resolve()
        self.memory_version = memory_version
        self.fleet_id = fleet_id
        self.embedding_client = embedding_client
        self.milvus_uri = milvus_uri or str(
            self.memory_dir / "fleet" / ".milvus" / "fleet.db"
        )
        Path(self.milvus_uri).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(uri=self.milvus_uri)
        self.collection = fleet_collection_name(memory_version)

    def close(self) -> None:
        self.client.close()

    def _assert_writable(self) -> None:
        if not self.client.has_collection(collection_name=self.collection):
            return
        description = self.client.describe_collection(collection_name=self.collection)
        if str((description.get("properties") or {}).get("frozen", "false")).lower() == "true":
            raise RuntimeError(f"fleet collection {self.collection!r} is frozen")

    def _ensure_collection(self) -> str:
        if self.client.has_collection(collection_name=self.collection):
            return self.collection
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="experience_id", datatype=DataType.VARCHAR, max_length=128, is_primary=True)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
        for field, length in (("fleet_id", 64), ("embodiment_id", 64), ("task_family", 128)):
            schema.add_field(field_name=field, datatype=DataType.VARCHAR, max_length=length)
        schema.add_field(field_name="source_robots", datatype=DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=64, max_length=64)
        schema.add_field(field_name="episode_uri", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="task_language", datatype=DataType.VARCHAR, max_length=4096)
        schema.add_field(field_name="memory_ids", datatype=DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=64, max_length=128)
        schema.add_field(field_name="assets_json", datatype=DataType.VARCHAR, max_length=8192)
        schema.add_field(field_name="outcome", datatype=DataType.VARCHAR, max_length=16)
        schema.add_field(field_name="created_at", datatype=DataType.VARCHAR, max_length=64)
        index = self.client.prepare_index_params()
        index.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE")
        for field in ("fleet_id", "embodiment_id", "task_family", "outcome"):
            index.add_index(field_name=field, index_type="INVERTED")
        self.client.create_collection(
            collection_name=self.collection,
            schema=schema,
            index_params=index,
            consistency_level="Strong",
            properties={"embedding_model": "Qwen3-VL-Embedding-2B@2026.10"},
        )
        return self.collection

    def _episodes(self) -> list[Episode]:
        episodes = []
        for robot_dir in sorted(self.memory_dir.iterdir()):
            version_dir = robot_dir / "_internal" / "agfs" / "episodes" / self.memory_version
            if not version_dir.is_dir():
                continue
            for path in sorted(version_dir.glob("*.json")):
                episode = Episode.model_validate_json(path.read_bytes())
                if episode.robot == robot_dir.name:
                    episodes.append(episode)
        return episodes

    def _vector(self, episode: Episode) -> list[float]:
        response = self.embedding_client.encode(
            text=episode.task_language,
            image_uris=[episode.assets.first_frame],
        )
        vector = response.get("vector")
        if len(vector) != VECTOR_DIM:
            raise ValueError("fleet embedding has the wrong dimension")
        return [float(value) for value in vector]

    @staticmethod
    def _similarity(left: list[float], right: list[float]) -> float:
        numerator = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if not left_norm or not right_norm:
            return 0.0
        return numerator / (left_norm * right_norm)

    def _audit(self, action: str, experience: dict[str, Any]) -> None:
        path = (
            self.memory_dir
            / "fleet"
            / "_internal"
            / "fleet-audit"
            / f"{self.memory_version}.jsonl"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "action": action,
                        "created_at": datetime.now(UTC).isoformat(),
                        "experience": experience,
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    def _candidate(self, experience: dict[str, Any]) -> None:
        path = (
            self.memory_dir
            / "fleet"
            / "_internal"
            / "fleet-candidates"
            / self.memory_version
            / f"{experience['experience_id']}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(experience, indent=2) + "\n", encoding="utf-8")

    def promote(self, task_family: str, *, threshold: float = 0.95) -> dict[str, Any]:
        self._assert_writable()
        candidates = [
            episode
            for episode in self._episodes()
            if episode.outcome == "success"
            and episode.embodiment_id
            and task_family in episode.memory_ids
        ]
        by_embodiment: dict[str, list[Episode]] = {}
        for episode in candidates:
            by_embodiment.setdefault(episode.embodiment_id, []).append(episode)
        robots = {episode.robot for episode in candidates}
        if len(by_embodiment) > 1 and len(robots) >= 2:
            experience = self._candidate_payload(task_family, candidates)
            self._candidate(experience)
            return {"status": "manual_review", "experience": experience}
        for embodiment_id, episodes in by_embodiment.items():
            if len({episode.robot for episode in episodes}) < 2:
                continue
            episodes = sorted(episodes, key=lambda episode: (episode.robot, episode.episode_id))
            vectors = [self._vector(episode) for episode in episodes]
            if any(
                self._similarity(vectors[0], vector) < threshold
                for vector in vectors[1:]
            ):
                continue
            experience = self._candidate_payload(task_family, episodes, embodiment_id)
            self._assert_writable()
            self._ensure_collection()
            self.client.upsert(
                collection_name=self.collection,
                data=[self._row(experience, vectors[0])],
            )
            self._audit("promote", experience)
            return {"status": "promoted", "experience": experience}
        if candidates:
            experience = self._candidate_payload(task_family, candidates)
            self._candidate(experience)
            return {"status": "manual_review", "experience": experience}
        return {"status": "no_candidates", "experience": None}

    def _candidate_payload(
        self,
        task_family: str,
        episodes: list[Episode],
        embodiment_id: str | None = None,
    ) -> dict[str, Any]:
        episodes = sorted(episodes, key=lambda episode: (episode.robot, episode.episode_id))
        representative = episodes[0]
        experience_id = hashlib.sha256(
            json.dumps(
                {
                    "task_family": task_family,
                    "embodiment_id": embodiment_id or representative.embodiment_id,
                    "episodes": [episode.episode_id for episode in episodes],
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return {
            "experience_id": experience_id,
            "fleet_id": self.fleet_id,
            "embodiment_id": embodiment_id or representative.embodiment_id,
            "task_family": task_family,
            "source_robots": sorted({episode.robot for episode in episodes}),
            "episode_uri": (
                f"agfs://episodes/{self.memory_version}/{representative.episode_id}.json"
            ),
            "task_language": representative.task_language,
            "memory_ids": representative.memory_ids,
            "assets": representative.assets.model_dump(mode="json"),
            "outcome": representative.outcome,
            "created_at": representative.created_at.isoformat(),
        }

    @staticmethod
    def _row(experience: dict[str, Any], vector: list[float]) -> dict[str, Any]:
        return {
            **{key: value for key, value in experience.items() if key != "assets"},
            "vector": vector,
            "assets_json": json.dumps(experience["assets"], sort_keys=True),
        }

    def demote(self, experience_id: str) -> dict[str, Any]:
        self._assert_writable()
        rows = self.client.query(
            collection_name=self.collection,
            filter=f'experience_id == "{experience_id}"',
            output_fields=["experience_id"],
            limit=1,
        )
        if not rows:
            raise ValueError(f"fleet experience not found: {experience_id}")
        self.client.delete(
            collection_name=self.collection,
            filter=f'experience_id == "{experience_id}"',
        )
        self._audit("demote", {"experience_id": experience_id})
        return {"status": "demoted", "experience_id": experience_id}

    def snapshot_records(self, task_families: set[str]) -> list[dict[str, Any]]:
        if not self.client.has_collection(collection_name=self.collection):
            return []
        self.client.load_collection(collection_name=self.collection)
        rows = self.client.query(
            collection_name=self.collection,
            filter=f'fleet_id == "{self.fleet_id}"',
            output_fields=["experience_id", "task_family"],
            limit=10000,
        )
        allowed = {row["experience_id"] for row in rows if row["task_family"] in task_families}
        return [
            experience
            for experience in self._all_records()
            if experience["experience_id"] in allowed
        ]

    def _all_records(self) -> list[dict[str, Any]]:
        self.client.load_collection(collection_name=self.collection)
        rows = self.client.query(
            collection_name=self.collection,
            filter=f'fleet_id == "{self.fleet_id}"',
            output_fields=[
                "vector",
                "experience_id",
                "fleet_id",
                "embodiment_id",
                "task_family",
                "source_robots",
                "episode_uri",
                "task_language",
                "memory_ids",
                "assets_json",
                "outcome",
                "created_at",
            ],
            limit=10000,
        )
        return [
            {**row, "assets": json.loads(row.pop("assets_json")), "scope": "fleet"}
            for row in rows
        ]

    def search(self, query_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.client.has_collection(collection_name=self.collection):
            return []
        response = self.embedding_client.encode(text=query_text, image_uris=[])
        vector = response.get("vector")
        if len(vector) != VECTOR_DIM:
            raise ValueError("fleet query embedding has the wrong dimension")
        self.client.load_collection(collection_name=self.collection)
        matches = self.client.search(
            collection_name=self.collection,
            data=[vector],
            anns_field="vector",
            filter=f'fleet_id == "{self.fleet_id}"',
            limit=top_k,
            output_fields=[
                "experience_id",
                "fleet_id",
                "embodiment_id",
                "task_family",
                "source_robots",
                "episode_uri",
                "task_language",
                "memory_ids",
                "assets_json",
                "outcome",
                "created_at",
            ],
            search_params={"metric_type": "COSINE"},
        )
        results = []
        for hit in matches[0] if matches else []:
            row = hit.get("entity") or hit
            row["assets"] = json.loads(row.pop("assets_json"))
            row["scope"] = "fleet"
            results.append(row)
        return results
