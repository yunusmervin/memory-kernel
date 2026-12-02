# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Canonical DSH session JSON records."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DshSession(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(min_length=1, max_length=128, pattern=r"^[^/\\]+$")
    turn: int = Field(ge=0)
    robot: str = Field(min_length=1, max_length=64)
    memory_version: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    created_at: datetime
    summary: str = Field(min_length=1)
    payload: dict[str, Any]
    memory_ids: list[str] = Field(default_factory=list, max_length=64)

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a timezone")
        return value

    @field_validator("memory_ids")
    @classmethod
    def validate_memory_ids(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("memory_ids must not contain empty identifiers")
        return values

    @property
    def session_key(self) -> str:
        return f"{self.session_id}:{self.turn}"

    @property
    def session_uri(self) -> str:
        return (
            f"agfs://dsh-sessions/{self.memory_version}/"
            f"{self.session_id}/{self.turn}.json"
        )
