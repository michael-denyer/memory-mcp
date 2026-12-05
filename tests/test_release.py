"""Exercise the release gates without publishing or authenticating."""

import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = runpy.run_path(str(ROOT / "scripts/release.py"))


@pytest.fixture
def files():
    return {name: (ROOT / name).read_text() for name in RELEASE["MANIFESTS"]}


def test_bump_and_check_from_another_directory(tmp_path, files):
    original = RELEASE["validate"](files)
    for name in [*files, "scripts/release.py", "scripts/bump-version.sh"]:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, dest)
    new = f"{int(original.split('.')[0]) + 1}.0.0"
    subprocess.run(
        ["bash", tmp_path / "scripts/bump-version.sh", new],
        env={
            **os.environ,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        },
        check=True,
    )
    updated = {name: (tmp_path / name).read_text() for name in files}
    assert RELEASE["validate"](updated, "v" + new) == new
    with pytest.raises(ValueError, match="Release tag"):
        RELEASE["validate"](updated, original)


@pytest.mark.parametrize(
    "name, nested",
    [
        ("server.json", None),
        ("server.json", "packages"),
        (".claude-plugin/plugin.json", None),
        (".claude-plugin/marketplace.json", "plugins"),
    ],
)
def test_disagreeing_manifest_blocks_publish(files, name, nested):
    data = json.loads(files[name])
    record = data[nested][0] if nested else data
    record["version"] = "unexpected"
    files[name] = json.dumps(data)
    with pytest.raises(ValueError, match="does not match"):
        RELEASE["validate"](files)


def test_bad_archive_fails_before_extraction(tmp_path):
    def stub(name, body):
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o700)

    stub("uname", 'if [ "$1" = "-s" ]; then echo Linux; else echo x86_64; fi')
    stub("curl", "echo tampered > mcp-publisher_linux_amd64.tar.gz")
    stub("tar", 'touch "$RUNNER_TEMP/extracted"')
    if not shutil.which("sha256sum"):
        stub("sha256sum", 'exec shasum -a 256 "$@"')
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "RUNNER_TEMP": str(tmp_path),
    }
    result = subprocess.run(
        ["bash", ROOT / "scripts/install-publisher.sh"], env=env, capture_output=True
    )
    assert result.returncode != 0
    assert b"FAILED" in result.stdout
    assert not (tmp_path / "extracted").exists()


def test_bump_leaves_unrelated_plugins_unchanged(files):
    old = RELEASE["validate"](files)
    key = ".claude-plugin/marketplace.json"
    obj = json.loads(files[key])
    unrelated = {"name": "another-plugin", "version": old}
    obj["plugins"].insert(0, unrelated)
    files[key] = json.dumps(obj)
    RELEASE["bump"](files, old, "123.0.0")
    assert json.loads(files[key])["plugins"][0] == unrelated
