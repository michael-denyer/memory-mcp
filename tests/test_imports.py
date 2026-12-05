import asyncio
import json
import subprocess

from click.testing import CliRunner
from fastmcp import Client

from memory_mcp.cli import cli
from memory_mcp.project import get_current_project_id
from memory_mcp.storage import Storage


def test_bootstrap_root_controls_owner_and_file_access(tmp_path, temp_settings, monkeypatch):
    from memory_mcp.server import mcp
    from memory_mcp.server.tools import seeding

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

    storage = Storage(temp_settings)
    monkeypatch.setattr(seeding, "storage", storage)

    async def exercise():
        async with Client(mcp) as client:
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
