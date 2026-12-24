"""The client reference and live checks must match the actual tool registry."""

import ast
import asyncio
import re
from pathlib import Path

from memory_mcp.server import create_server

ROOT = Path(__file__).resolve().parents[1]


def test_documented_tools_and_parameters_match_registry():
    tools = asyncio.run(create_server().list_tools())
    expected = {tool.name: set(tool.parameters.get("properties", {})) for tool in tools}
    reference = (ROOT / "docs/REFERENCE.md").read_text()
    rows = re.findall(r"^\| `(\w+)\((.*?)\)`", reference, re.M)
    documented = {name: set(args.split(", ")) if args else set() for name, args in rows}
    assert len(rows) == len(expected)
    assert documented == expected

    api = (ROOT / "docs/API.md").read_text()
    assert set(re.findall(r"^#### `(\w+)`", api, re.M)) == set(expected)

    skill = (ROOT / ".claude/skills/test-memory/SKILL.md").read_text()
    assert set(re.findall(r"`([a-z_]+)`", skill)) == set(expected)
    commands = list((ROOT / "commands").glob("*.md"))
    assert set(re.findall(r"/memory-mcp:([\w-]+)", reference)) == {p.stem for p in commands}
    for path in commands:
        assert set(re.findall(r"mcp__memory__(\w+)", path.read_text())) <= expected.keys()


def test_example_calls_match_registry():
    tools = asyncio.run(create_server().list_tools())
    params = {tool.name: tool.parameters.get("properties", {}) for tool in tools}

    calls = []
    for path in (ROOT / "docs/examples").glob("*.md"):
        calls += re.findall(r"\[calls (\w+\(.*?\))\]", path.read_text(), re.S)
    assert calls
    for call in calls:
        node = ast.parse(" ".join(call.split()), mode="eval").body
        assert node.func.id in params, call
        for keyword in node.keywords:
            assert keyword.arg in params[node.func.id], call
            allowed = params[node.func.id][keyword.arg].get("enum")
            assert allowed is None or ast.literal_eval(keyword.value) in allowed, call

    skill = (ROOT / "skills/memory-mcp/SKILL.md").read_text()
    rows = re.findall(r"^\| `(\w+)\((.*?)\)`", skill, re.M)
    assert rows
    for name, args in rows:
        assert set(args.split(", ") if args else []) <= params[name].keys(), name


def test_code_map_paths_exist():
    doc = ROOT / "docs/CODEMAP.md"
    for target in re.findall(r"\]\(([^)#]+)", doc.read_text()):
        assert (doc.parent / target).is_file()
