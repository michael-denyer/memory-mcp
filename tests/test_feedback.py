import asyncio
import json

import pytest
from click.testing import CliRunner
from fastmcp import Client

from memory_mcp.cli import cli
from memory_mcp.storage import MemoryType, Storage


def test_mcp_delivery_and_bound_session(temp_settings, monkeypatch):
    from memory_mcp.server import app
    from memory_mcp.server.tools import cold_storage, retrieval

    s = Storage(temp_settings)
    for module in (app, cold_storage, retrieval):
        monkeypatch.setattr(module, "storage", s)
    monkeypatch.setenv("MEMORY_MCP_DB_PATH", str(s.db_path))
    query = "use the magic_widget coordinator"

    async def call():
        async with Client(app.mcp) as client:
            await client.call_tool("remember", {"content": query, "session_id": "client"})
            reply = await client.call_tool("recall", {"query": query, "session_id": "client"})
            assert len(reply.structured_content["memories"]) == 1
            await client.call_tool("mark_memory_used", {"memory_id": 1, "session_id": "client"})

    asyncio.run(call())
    m = s.get_memory(1)
    assert (m.access_count, m.retrieved_count, m.exposure_count, m.used_count) == (1, 1, 1, 1)
    assert m.utility_score == pytest.approx(0.4)
    with s._connection() as conn:
        assert conn.execute("SELECT count(*) FROM retrieval_events").fetchone()[0] == 1
        assert conn.execute("SELECT session_id FROM injection_log").fetchone()[0] == "client"
    for key, success in (("client", True), ("unknown", False)):
        r = CliRunner().invoke(
            cli, ["--json", "pre-compact"], input=json.dumps({"session_id": key})
        )
        assert json.loads(r.stdout)["success"] is success
    s.close()


def test_stop_credits_latest_same_session_exposure_once(temp_settings):
    s = Storage(temp_settings)
    for project in ("A", "B"):
        mid, _ = s.store_memory("use shared_widget", MemoryType.PROJECT, project_id=project)
        s.log_injection(mid, "hook", session_id=project, project_id=project)
    for _ in range(4):
        s.mark_used_memories("shared_widget", session_id="A", project_id="A")
    assert s.mark_retrieval_used(1, session_id="A") == 0
    m = s.get_memory(1)
    assert (m.used_count, m.exposure_count, m.retrieved_count) == (1, 1, 0)
    assert m.utility_score == pytest.approx(0.4)
    assert s.get_memory(2).used_count == 0
    s.close()


def test_feedback_promotes_on_stop_and_batches_are_counted_once(
    temp_settings, monkeypatch, tmp_path
):
    s = Storage(temp_settings)
    for text in ("shared_widget utility", "different"):
        s.store_memory(text, MemoryType.PROJECT)
    for _ in range(3):
        s.log_injections_batch([1, 2], "hook", session_id="client")
        s.mark_retrieval_used(1, session_id="client")
    assert s.analyze_injection_patterns()["co_injected_pairs"][0]["co_occurrence"] == 3
    for _ in range(2):
        s.log_injection(1, "hook", session_id="client")
    assert len(s.improve_hot_cache_from_injections()["promoted"]) == 1
    s.close()
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps(
            {"message": {"role": "assistant", "content": "the shared_widget worked this time"}}
        )
    )
    monkeypatch.setenv("MEMORY_MCP_DB_PATH", str(s.db_path))
    result = CliRunner().invoke(
        cli,
        ["log-response"],
        input=json.dumps({"session_id": "client", "transcript_path": str(transcript)}),
    )
    assert result.exit_code == 0
    assert s.get_memory(1).promotion_source.value == "feedback"
    s.close()


def test_failed_delivery_rolls_back_all_counters(temp_settings, monkeypatch):
    s = Storage(temp_settings)
    s.store_memory("use widget", MemoryType.PROJECT)

    def fail(*args):
        raise RuntimeError("promotion failed")

    monkeypatch.setattr(s, "check_auto_promote", fail)
    with pytest.raises(RuntimeError):
        s.recall("use widget")
    m = s.get_memory(1)
    assert m.retrieved_count == m.exposure_count == m.access_count == 0
    assert not s.get_recent_injections()
    s.close()
