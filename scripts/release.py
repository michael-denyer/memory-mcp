"""Verify release versions before publication, or bump the same fields together."""

import argparse
import json
import re
import tomllib
from pathlib import Path

MANIFESTS = (
    "pyproject.toml",
    "uv.lock",
    "server.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/marketplace.json",
    "skills/memory-mcp/SKILL.md",
)
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


def marketplace_entry(marketplace: dict, name: str) -> dict:
    entries = [p for p in marketplace["plugins"] if p["name"] == name]
    if len(entries) != 1:
        raise ValueError("Expected one marketplace listing for " + name)
    return entries[0]


def validate(files: dict[str, str], tag: str = "") -> str:
    project = tomllib.loads(files["pyproject.toml"])["project"]
    version = project["version"]
    if not VERSION.fullmatch(version):
        raise ValueError(f"Invalid package version {version!r}")
    if tag and tag.removeprefix("v") != version:
        raise ValueError(f"Release tag {tag!r} does not match {version}")
    server = json.loads(files["server.json"])
    (package,) = server["packages"]
    if package["identifier"] != project["name"] or package["registryType"] != "pypi":
        raise ValueError("Registry package does not match the PyPI project")
    plugin = json.loads(files[".claude-plugin/plugin.json"])
    listing = marketplace_entry(
        json.loads(files[".claude-plugin/marketplace.json"]), plugin["name"]
    )
    (locked,) = [
        p
        for p in tomllib.loads(files["uv.lock"])["package"]
        if p["name"] == project["name"] and p["source"] == {"editable": "."}
    ]
    skill = re.search(r'^version: "(.*)"$', files["skills/memory-mcp/SKILL.md"], re.MULTILINE)
    if skill is None:
        raise ValueError("Cannot locate the bundled skill version")
    for label, record in (
        ("registry", server),
        ("registry package", package),
        ("plugin", plugin),
        ("marketplace", listing),
        ("uv.lock", locked),
        ("skill", {"version": skill[1]}),
    ):
        if record["version"] != version:
            raise ValueError(f"{label} version {record['version']!r} does not match {version}")
    return version


def bump(files: dict[str, str], old: str, new: str) -> None:
    if not VERSION.fullmatch(new):
        raise ValueError("Expected a version of the form X.Y.Z")
    # Limit TOML edits to the project. Preserve comments and dependency versions.
    name = tomllib.loads(files["pyproject.toml"])["project"]["name"]
    toml_prefix = f'name = "{name}"\nversion = "'
    for path, prefix in (
        ("pyproject.toml", toml_prefix),
        ("uv.lock", toml_prefix),
        ("skills/memory-mcp/SKILL.md", '\nversion: "'),
    ):
        needle = f'{prefix}{old}"'
        if files[path].count(needle) != 1:
            raise ValueError(f"Cannot locate a unique project version in {path}")
        files[path] = files[path].replace(needle, f'{prefix}{new}"')
    for path in (p for p in MANIFESTS if p.endswith(".json")):
        obj = json.loads(files[path])
        if path == "server.json":
            obj["packages"][0]["version"] = new
        if path.endswith("marketplace.json"):
            plugin_name = json.loads(files[".claude-plugin/plugin.json"])["name"]
            marketplace_entry(obj, plugin_name)["version"] = new
        else:
            obj["version"] = new
        files[path] = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    validate(files, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tag", default="")
    mode.add_argument("--bump")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = {name: (root / name).read_text(encoding="utf-8") for name in MANIFESTS}
    version = validate(files, args.tag)
    if args.bump is not None and args.bump != version:
        bump(files, version, args.bump)
        for name, text in files.items():
            (root / name).write_text(text, encoding="utf-8")
        version = args.bump
    print(f"Verified release {version}")


if __name__ == "__main__":
    main()
