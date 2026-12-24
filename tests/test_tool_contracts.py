"""The client reference and live checks must match the actual tool registry."""

import ast
import asyncio
import re
from pathlib import Path

from jsonschema import Draft202012Validator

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
        text = path.read_text()
        assert set(re.findall(r"mcp__memory__(\w+)", text)) <= expected.keys()
        assert set(re.findall(r"/memory-mcp:([\w-]+)", text)) <= {p.stem for p in commands}


def _assert_valid_call(call, schemas):
    node = ast.parse(" ".join(call.split()), mode="eval").body
    assert node.func.id in schemas, call
    schema = schemas[node.func.id]
    params = schema["properties"]
    assert len(node.args) <= len(params), call
    args = dict(zip(params, node.args, strict=False)) | {k.arg: k.value for k in node.keywords}
    assert set(schema.get("required", [])) <= args.keys() <= params.keys(), call
    for name, value in args.items():
        if not isinstance(value, ast.Name):  # a bare name such as session_id is a placeholder
            Draft202012Validator(params[name]).validate(ast.literal_eval(value))


def test_example_calls_match_registry():
    tools = asyncio.run(create_server().list_tools())
    schemas = {tool.name: tool.parameters for tool in tools}
    examples = [path.read_text() for path in (ROOT / "docs/examples").glob("*.md")]
    skill = (ROOT / "skills/memory-mcp/SKILL.md").read_text()

    example_calls = re.findall(r"\[calls (\w+\(.*?\))\]", "\n".join(examples), re.S)
    skill_calls = re.findall(r"^\w+\(.*\)$", skill, re.M)
    assert example_calls and skill_calls
    for call in example_calls + skill_calls:
        _assert_valid_call(call, schemas)

    for text in [*examples, skill]:
        assert set(re.findall(r"`(\w+)\(", text)) <= schemas.keys()
    rows = re.findall(r"^\| `(\w+)\((.*?)\)`", skill, re.M)
    assert rows
    for name, args in rows:
        assert set(args.split(", ") if args else []) <= schemas[name]["properties"].keys(), name


def test_code_map_paths_exist():
    doc = ROOT / "docs/CODEMAP.md"
    for target in re.findall(r"\]\(([^)#]+)", doc.read_text()):
        assert (doc.parent / target).is_file()
