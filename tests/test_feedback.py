import asyncio
import json

import pytest
from click.testing import CliRunner
from fastmcp import Client

from memory_mcp.cli import cli
from memory_mcp.storage import MemoryType, Storage


def test_mcp_delivery_and_bound_session(temp_settings, monkeypatch):
    from memory_mcp.server import create_server

    s = Storage(temp_settings)
    monkeypatch.setenv("MEMORY_MCP_DB_PATH", str(s.db_path))
    query = "use the magic_widget coordinator"

    async def call():
        async with Client(create_server(s)) as client:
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

    monkeypatch.setattr("memory_mcp.storage.search.check_auto_promote", fail)
    with pytest.raises(RuntimeError):
        s.recall("use widget")
    m = s.get_memory(1)
    assert m.retrieved_count == m.exposure_count == m.access_count == 0
    assert not s.get_recent_injections()
    s.close()


@pytest.mark.parametrize("retain", [False, True])
def test_related_mcp_delivery_shares_batch_and_excludes_other_projects(temp_settings, retain):
    from memory_mcp.project import get_current_project_id
    from memory_mcp.server import create_server
    from memory_mcp.storage import RelationType

    temp_settings.retrieval_tracking_enabled = retain
    s = Storage(temp_settings)
    owner = get_current_project_id()
    query = "prepare release with coordinator_a"
    s.store_memory(query, MemoryType.PROJECT, project_id=owner)
    s.store_memory("verify_checksum metadata", MemoryType.PROJECT, project_id=owner)
    s.store_memory("private", MemoryType.PROJECT, project_id="other")
    for mid in (2, 3):
        s.link_memories(1, mid, RelationType.DEPENDS_ON)
    s.link_memories(2, 1, RelationType.RELATES_TO)

    async def exercise():
        async with Client(create_server(s)) as client:
            response = await client.call_tool(
                "recall",
                {
                    "query": query,
                    "limit": 1,
                    "session_id": "s",
                    "include_related": True,
                    "expand_relations": False,
                },
            )
            related = response.structured_content["related_memories"]
            assert [r["memory"]["id"] for r in related] == [2]

    try:
        asyncio.run(exercise())
        with s._connection() as conn:
            assert conn.execute("SELECT count(*) FROM retrieval_events").fetchone()[0] == 2 * retain
            assert tuple(
                conn.execute(
                    "SELECT count(*), count(DISTINCT batch_id) FROM injection_log "
                    "WHERE session_id='s'"
                ).fetchone()
            ) == (2, 1)
        assert s.get_memory(2).access_count == 0
        assert s.get_memory(2).retrieved_count == 1
        assert s.mark_retrieval_used(2, session_id="s") == 1
        assert s.get_memory(3).exposure_count == 0
        assert s.get_graph_data(limit=1)["edges"] == []
    finally:
        s.close()
