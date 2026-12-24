"""Exercise the release gates without publishing or authenticating."""

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from coverage import Coverage
from coverage.results import should_fail_under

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


def test_stale_skill_version_blocks_publish(files):
    name = "skills/memory-mcp/SKILL.md"
    text = (ROOT / name).read_text()
    files[name] = re.sub(r'^version: ".*"$', 'version: "0.0.1"', text, count=1, flags=re.M)
    assert files[name] != text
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


def test_ci_workflow_preserves_required_check_names_and_locked_sync():
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    # Required ruleset check names are `lint` and `test (3.12)`; job-level name overrides break them
    assert "\n  lint:\n    runs-on:" in ci
    assert "\n  test:\n    runs-on:" in ci
    assert "uv sync --frozen" not in ci
    assert "uv sync --locked --group dev" in ci
    assert "uv sync --locked --only-group dev" in ci


def test_ci_covers_the_python_version_the_docker_image_ships():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = re.search(r"^FROM python:(\d+\.\d+)-", dockerfile, re.M)[1]
    assert version in json.loads(re.search(r"python-version: (\[.*\])", ci)[1])
    assert f"Programming Language :: Python :: {version}" in project["classifiers"]


def test_a_later_push_to_main_does_not_cancel_ci():
    # The publish gate needs a successful CI run on the exact commit that is tagged.
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "github.event_name == 'push' && github.sha || github.ref" in ci
    assert "cancel-in-progress: ${{ github.event_name != 'push' }}" in ci


def test_coverage_just_below_the_floor_fails_ci():
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    floor = float(re.search(r"--cov-fail-under=(\d+)", ci)[1])
    config = Coverage(data_file=None, config_file=str(ROOT / "pyproject.toml"))
    precision = config.get_option("report:precision")
    assert should_fail_under(floor - 0.4, floor, precision)
    assert not should_fail_under(floor, floor, precision)


def test_publish_workflow_separates_build_and_attest_with_pinned_build_constraints():
    publish = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    constraints = (ROOT / ".github/build-constraints.txt").read_text(encoding="utf-8")
    build_block = publish.split("\n  build:\n", 1)[1].split("\n  attest:\n", 1)[0]
    attest_block = publish.split("\n  attest:\n", 1)[1].split("\n  pypi:\n", 1)[0]

    # build job must not hold OIDC or attestation permissions and must use hash-pinned build deps
    assert "id-token:" not in build_block
    assert "attestations:" not in build_block
    expected_build = "uv build --build-constraints .github/build-constraints.txt --require-hashes"
    assert expected_build in build_block
    # attest job verifies checksums and attests without running uv build
    assert "uv build" not in attest_block
    assert "EXPECTED_MANIFEST_SHA256" in attest_block
    assert "actions/attest-build-provenance@" in attest_block
    # build constraints file pins hatchling with sha256 hashes
    assert "hatchling==" in constraints
    assert "--hash=sha256:" in constraints
