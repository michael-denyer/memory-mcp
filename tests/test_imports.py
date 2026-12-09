import asyncio
import json
import subprocess

from click.testing import CliRunner
from fastmcp import Client

from memory_mcp.cli import cli
from memory_mcp.project import get_current_project_id
from memory_mcp.storage import Storage


def test_bootstrap_root_controls_owner_and_file_access(tmp_path, temp_settings, monkeypatch):
    from memory_mcp.server import create_server

    root = tmp_path / "selected"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    outside = tmp_path / "secret.md"
    outside.write_text("This outside file must never be imported.")
    (root / "README.md").symlink_to(outside)
    (root / "linked").symlink_to(tmp_path, target_is_directory=True)
    (root / "CONTRIBUTING.md").write_text("Use the selected project coordinator for every job.")
    (root / "extra.md").write_text("Use the secondary builder for experimental targets.")
    (root / "huge.md").write_bytes(b"a" * (4 * 1024 * 1024 + 1))
    owner = get_current_project_id(str(root))
    assert owner and owner != get_current_project_id()
    monkeypatch.setenv("MEMORY_MCP_DB_PATH", str(temp_settings.db_path))
    result = CliRunner().invoke(cli, ["--json", "bootstrap", "-r", str(root)])
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)["errors"]) == 1

    temp_settings.allowed_roots = [str(root)]
    storage = Storage(temp_settings)

    async def exercise():
        async with Client(create_server(storage)) as client:
            res = await client.call_tool(
                "bootstrap_project",
                {
                    "root_path": str(root),
                    "file_patterns": [
                        str(outside),
                        "../secret.md",
                        "linked/secret.md",
                        "huge.md",
                        "extra.md",
                    ],
                },
            )
            assert len(res.structured_content["errors"]) == 4
            assert res.structured_content["memories_created"] == 1

    asyncio.run(exercise())
    for mid in (1, 2):
        memory = storage.get_memory(mid)
        assert memory.project_id == owner
        assert "outside" not in memory.content
    assert storage.get_memory(3) is None
    storage.close()


def test_read_document_blocks_sensitive_descendants_and_case_aliases(tmp_path, monkeypatch):
    import pytest

    from memory_mcp.import_files import is_sensitive_path, read_document

    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    aws_dir = fake_home / ".aws"
    gcloud_dir = fake_home / ".config" / "gcloud"
    project_dir = fake_home / "project"
    for d in (ssh_dir, aws_dir, gcloud_dir, project_dir):
        d.mkdir(parents=True)

    (ssh_dir / "config").write_text("Host prod\n  IdentityFile ~/.ssh/id_ed25519\n")
    (aws_dir / "credentials").write_text("[default]\naws_access_key_id=example\n")
    (gcloud_dir / "application_default_credentials.json").write_text('{"type": "authorized_user"}')
    (project_dir / "README.md").write_text("Safe project documentation.\n")

    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    # Descendants of denied directories under an allowed parent root must be rejected
    with pytest.raises(ValueError, match="sensitive directory"):
        read_document(fake_home, fake_home / ".ssh" / "config")
    with pytest.raises(ValueError, match="sensitive directory"):
        read_document(fake_home, fake_home / ".aws" / "credentials")
    with pytest.raises(ValueError, match="sensitive directory"):
        read_document(
            fake_home,
            fake_home / ".config" / "gcloud" / "application_default_credentials.json",
        )

    # Root itself inside a sensitive directory (including nested subdirs) must be rejected
    nested_ssh = ssh_dir / "nested"
    nested_ssh.mkdir()
    (nested_ssh / "note.txt").write_text("nested sensitive")
    with pytest.raises(ValueError, match="sensitive directory"):
        read_document(ssh_dir, ssh_dir / "config")
    with pytest.raises(ValueError, match="sensitive directory"):
        read_document(nested_ssh, nested_ssh / "note.txt")

    # Case-aliased paths must always be flagged by is_sensitive_path (even on case-sensitive FS)
    assert is_sensitive_path(fake_home / ".SSH" / "config") is True
    assert is_sensitive_path(fake_home / ".Aws" / "credentials") is True
    assert is_sensitive_path(fake_home / ".CONFIG" / "GCLOUD" / "creds.json") is True
    assert is_sensitive_path(fake_home / "project" / "README.md") is False

    # On case-insensitive volumes (macOS APFS), read_document rejects case aliases via fstat
    if (fake_home / ".SSH").exists():
        with pytest.raises(ValueError, match="sensitive directory"):
            read_document(fake_home, fake_home / ".SSH" / "config")

    # Non-sensitive siblings under the same allowed parent root remain readable
    assert "Safe project documentation" in read_document(fake_home, project_dir / "README.md")
