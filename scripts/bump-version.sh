#!/usr/bin/env bash
# Bump version in all locations that need manual updates.
# Usage: ./scripts/bump-version.sh 0.9.1

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <new-version>"
    echo "Example: $0 0.9.1"
    exit 1
fi

NEW_VERSION="$1"

# Validate version format
if ! [[ "$NEW_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Error: Version must be in format X.Y.Z (e.g., 0.9.1)"
    exit 1
fi

echo "Bumping version to $NEW_VERSION"

python3 - "$NEW_VERSION" <<'PY'
import re
import sys
from pathlib import Path

new_ver = sys.argv[1]

replacements = [
    (Path("pyproject.toml"), r'^version = ".*"', f'version = "{new_ver}"', re.MULTILINE),
    (Path("server.json"), r'"version": "[0-9]+\.[0-9]+\.[0-9]+"', f'"version": "{new_ver}"', 0),
    (Path(".claude-plugin/plugin.json"), r'"version": "[0-9]+\.[0-9]+\.[0-9]+"', f'"version": "{new_ver}"', 0),
    (Path(".claude-plugin/marketplace.json"), r'"version": "[0-9]+\.[0-9]+\.[0-9]+"', f'"version": "{new_ver}"', 0),
    (Path("skills/memory-mcp/SKILL.md"), r'^version: ".*"', f'version: "{new_ver}"', re.MULTILINE),
]

for path, pattern, repl, flags in replacements:
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(pattern, repl, text, flags=flags)
    if count == 0:
        raise SystemExit(f"Error: no version matched in {path}")
    path.write_text(updated, encoding="utf-8")
    print(f"  Updated {path}")
PY

echo ""
echo "Verification:"
grep -n "version" pyproject.toml | head -1
grep -n "version" server.json | head -2
grep -n "version" .claude-plugin/plugin.json | head -1
grep -n "version" .claude-plugin/marketplace.json | head -1
grep -n "^version:" skills/memory-mcp/SKILL.md | head -1

echo ""
echo "Done! Don't forget to:"
echo "  1. Update CHANGELOG.md"
echo "  2. Commit: git commit -am 'chore: bump version to $NEW_VERSION'"
echo "  3. Tag: git tag v$NEW_VERSION"
echo "  4. Push: git push && git push --tags"
