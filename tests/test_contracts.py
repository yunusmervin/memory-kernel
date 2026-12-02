# Copyright 2026 The IIE Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import asyncio
import json

import jsonschema
import yaml

from memory_kernel.mcp_server import READ_TOOLS, WRITE_TOOLS, create_mcp_server
from tests.dsh_session.test_dsh_session import session
from tests.mcp_server.test_mcp_server import REPO, TOKENS, kernel  # noqa: F401

CONTRACTS = REPO / "memory_kernel" / "contracts"


def _load(name: str):
    path = CONTRACTS / name
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_json_schemas_validate_real_models(kernel) -> None:  # noqa: F811
    episode_schema = _load("episode.schema.json")
    jsonschema.validators.validator_for(episode_schema).check_schema(episode_schema)
    jsonschema.validate(
        json.loads(kernel.episode.model_dump_json()), episode_schema
    )

    dsh_schema = _load("dsh-session.schema.json")
    jsonschema.validators.validator_for(dsh_schema).check_schema(dsh_schema)
    jsonschema.validate(session().model_dump(mode="json"), dsh_schema)


def test_mcp_tool_manifest_matches_registration(kernel) -> None:  # noqa: F811
    contract = _load("mcp-tools.yaml")
    assert contract["contract_version"] == "0.2.0"
    assert set(contract["tools"]) == READ_TOOLS | WRITE_TOOLS

    registered = asyncio.run(
        create_mcp_server(kernel.service, tokens=TOKENS, port=0).list_tools()
    )
    by_name = {tool.name: tool for tool in registered}
    for name, expected in contract["tools"].items():
        tool = by_name[name]
        assert tool.annotations.readOnlyHint is expected["read_only"]
        if expected["read_only"]:
            assert tool.annotations.destructiveHint is not True
        else:
            assert tool.annotations.destructiveHint is True
        properties = tool.inputSchema.get("properties", {})
        assert set(expected.get("required", [])) <= set(
            tool.inputSchema.get("required", [])
        )
        assert set(expected.get("required", [])) <= set(properties)
        assert set(expected.get("optional", [])).isdisjoint(
            tool.inputSchema.get("required", [])
        )
        for alternatives in expected.get("any_of", []):
            assert any(field in properties for field in alternatives)


def test_root_contracts_are_component_mirrors() -> None:
    root = REPO.parent / "contracts"
    for name in ("episode.schema.json", "dsh-session.schema.json", "mcp-tools.yaml"):
        assert (root / name).resolve() == (CONTRACTS / name).resolve()
