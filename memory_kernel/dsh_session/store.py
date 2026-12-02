# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Canonical, independently namespaced DSH session JSON storage."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from memory_kernel.dsh_session.model import DshSession
from memory_kernel.memory.freeze_state import (
    assert_corpus_writable,
    assert_episode_writable,
)


class DshSessionStore:
    def __init__(self, memory_root: str | Path) -> None:
        self.root = Path(memory_root).resolve()
        self.sessions_dir = self.root / "_internal" / "agfs" / "dsh-sessions"

    def _path(self, session_id: str, turn: int, memory_version: str) -> Path:
        for component in (session_id, memory_version):
            if (
                not component
                or component in {".", ".."}
                or Path(component).name != component
                or "/" in component
                or "\\" in component
            ):
                raise ValueError(f"invalid DSH session path component: {component!r}")
        if turn < 0:
            raise ValueError("turn must be nonnegative")
        path = self.sessions_dir / memory_version / session_id / f"{turn}.json"
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise PermissionError("DSH session path escapes robot memory")
        return resolved

    def read(self, *, session_id: str, turn: int, memory_version: str) -> DshSession:
        path = self._path(session_id, turn, memory_version)
        session = DshSession.model_validate_json(path.read_bytes())
        if (
            session.session_id != session_id
            or session.turn != turn
            or session.memory_version != memory_version
            or session.robot != self.root.name
        ):
            raise ValueError(f"DSH session metadata does not match its path: {path}")
        return session

    def write(self, session: DshSession) -> str:
        if session.robot != self.root.name:
            raise ValueError("DSH session robot differs from the memory root")
        assert_corpus_writable(self.root)
        assert_episode_writable(self.root, session.memory_version)
        path = self._path(
            session.session_id, session.turn, session.memory_version
        )
        payload = (session.model_dump_json(indent=2) + "\n").encode("utf-8")
        if path.exists():
            if path.read_bytes() != payload:
                raise FileExistsError(
                    f"DSH session already exists with different content: {path}"
                )
            return session.session_uri
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{session.turn}-", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return session.session_uri

    def records(self, memory_version: str) -> list[DshSession]:
        version_dir = self.sessions_dir / memory_version
        if not version_dir.is_dir():
            return []
        records = [
            DshSession.model_validate_json(path.read_bytes())
            for path in sorted(version_dir.glob("*/*.json"))
        ]
        for session in records:
            self.read(
                session_id=session.session_id,
                turn=session.turn,
                memory_version=memory_version,
            )
        return records
