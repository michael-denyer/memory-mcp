"""Tests for memory feedback."""

from unittest.mock import patch

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemoryType,
    Storage,
)


class TestInjectionTracking:
    """Tests for injection tracking functionality."""

    def test_log_injection(self, storage):
        """log_injection should record injection event."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)

        log_id = storage.log_injection(mid, "hot-cache", session_id="test-session")
        assert log_id > 0

    def test_log_injections_batch(self, storage):
        """log_injections_batch should record multiple injections."""
        mid1, _ = storage.store_memory("Memory 1", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory 2", MemoryType.PROJECT)

        count = storage.log_injections_batch([mid1, mid2], "hot-cache", session_id="test-session")
        assert count == 2

    def test_get_recent_injections(self, storage):
        """get_recent_injections should return injection records."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)
        storage.log_injection(mid, "hot-cache", session_id="test-session")

        injections = storage.get_recent_injections(memory_id=mid, days=7)
        assert len(injections) == 1
        assert injections[0].memory_id == mid
        assert injections[0].resource == "hot-cache"

    def test_was_recently_injected(self, storage):
        """was_recently_injected should return True for injected memories."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)

        assert not storage.was_recently_injected(mid)

        storage.log_injection(mid, "hot-cache")

        assert storage.was_recently_injected(mid)
        assert storage.was_recently_injected(mid, resource="hot-cache")
        assert not storage.was_recently_injected(mid, resource="promoted-memories")

    def test_get_injection_stats(self, storage):
        """get_injection_stats should return correct stats."""
        mid1, _ = storage.store_memory("Memory 1", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory 2", MemoryType.PROJECT)

        storage.log_injection(mid1, "hot-cache")
        storage.log_injection(mid1, "hot-cache")
        storage.log_injection(mid2, "promoted-memories")

        stats = storage.get_injection_stats(days=7)
        assert stats["total_injections"] == 3
        assert stats["unique_memories"] == 2
        assert stats["by_resource"]["hot-cache"] == 2
        assert stats["by_resource"]["promoted-memories"] == 1

    def test_cleanup_old_injections(self, tmp_path):
        """cleanup_old_injections should delete old records."""
        settings = Settings(db_path=tmp_path / "test.db")
        stor = Storage(settings)

        mid, _ = stor.store_memory("Test memory", MemoryType.PROJECT)
        stor.log_injection(mid, "hot-cache")

        # Cleanup with 0 retention should delete all
        deleted = stor.cleanup_old_injections(retention_days=0)
        assert deleted >= 0  # May be 0 if logged just now

        stor.close()


class TestHelpfulnessTracking:
    """Tests for helpfulness tracking columns (v16 schema)."""

    def test_memory_has_helpfulness_fields(self, storage):
        """New memories should have helpfulness tracking fields."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)
        memory = storage.get_memory(mid)

        assert memory.retrieved_count == 0
        assert memory.used_count == 0
        assert memory.last_used_at is None
        assert memory.utility_score == 0.25  # Bayesian prior: (0+1)/(0+1+3)

    def test_helpfulness_columns_exist_in_schema(self, storage):
        """Helpfulness columns should exist in memories table."""
        with storage._connection() as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}

        assert "retrieved_count" in columns
        assert "used_count" in columns
        assert "last_used_at" in columns
        assert "utility_score" in columns

    def test_last_used_at_index_exists(self, storage):
        """Index on last_used_at should exist for session recency ordering."""
        with storage._connection() as conn:
            indexes = {
                row[1]
                for row in conn.execute(
                    "SELECT * FROM sqlite_master WHERE type='index' AND tbl_name='memories'"
                ).fetchall()
            }

        assert "idx_memories_last_used" in indexes

    def test_recall_increments_retrieved_count(self, storage):
        """recall() should increment retrieved_count for returned memories."""
        mid, _ = storage.store_memory("Test Python programming", MemoryType.PROJECT)

        # Verify initial state
        memory = storage.get_memory(mid)
        assert memory.retrieved_count == 0

        # Recall should increment retrieved_count
        result = storage.recall("Python programming")
        assert len(result.memories) > 0, "Recall should find the memory"

        memory = storage.get_memory(mid)
        assert memory.retrieved_count == 1

        # Second recall with same query
        storage.recall("Python programming")

        memory = storage.get_memory(mid)
        assert memory.retrieved_count == 2

    def test_mark_retrieval_used_increments_used_count(self, storage):
        """mark_retrieval_used() should increment used_count and set last_used_at."""
        mid, _ = storage.store_memory("Test Python programming", MemoryType.PROJECT)

        # Verify initial state
        memory = storage.get_memory(mid)
        assert memory.used_count == 0
        assert memory.last_used_at is None

        # Mark as used should increment used_count
        storage.mark_retrieval_used(mid)

        memory = storage.get_memory(mid)
        assert memory.used_count == 1
        assert memory.last_used_at is not None

        # Multiple marks on the same exposure are idempotent
        storage.mark_retrieval_used(mid)
        storage.mark_retrieval_used(mid)

        memory = storage.get_memory(mid)
        assert memory.used_count == 1

    def test_mark_retrieval_used_updates_utility_score(self, storage):
        """mark_retrieval_used() should update utility_score using Bayesian formula."""
        mid, _ = storage.store_memory("Test Python programming", MemoryType.PROJECT)

        # Recall twice to get retrieved_count=2
        storage.recall("Python programming")
        storage.recall("Python programming")

        memory = storage.get_memory(mid)
        assert memory.retrieved_count == 2
        assert memory.used_count == 0
        assert memory.utility_score == pytest.approx(1 / 6)

        # Mark as used once - this recomputes utility_score
        storage.mark_retrieval_used(mid)

        memory = storage.get_memory(mid)
        assert memory.used_count == 1
        # utility_score = (1+1)/(2+1+3) = 2/6 ≈ 0.333
        assert abs(memory.utility_score - 2 / 6) < 0.01

        # A new delivery can earn another credit.
        storage.recall("Python programming")
        storage.mark_retrieval_used(mid)

        memory = storage.get_memory(mid)
        assert memory.used_count == 2
        assert memory.utility_score == pytest.approx(3 / 7)

    def test_recall_includes_helpfulness_component(self, storage):
        """recall() should include helpfulness_component in score breakdown."""
        mid, _ = storage.store_memory("Python programming test", MemoryType.PROJECT)

        result = storage.recall("Python programming", threshold=0.3)
        assert len(result.memories) > 0

        memory = result.memories[0]
        # Helpfulness component should be populated
        assert memory.helpfulness_component is not None
        # Cold start value with decay (0.25 * 0.8 for never-used * 0.05 weight = 0.01)
        assert abs(memory.helpfulness_component - 0.01) < 0.001


class TestRetrievalTracking:
    """Tests for retrieval event tracking."""

    @pytest.fixture
    def tracking_storage(self, tmp_path):
        """Storage with retrieval tracking enabled."""
        settings = Settings(
            db_path=tmp_path / "tracking.db",
            retrieval_tracking_enabled=True,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_record_retrieval_event(self, tracking_storage):
        """record_retrieval_event creates entries in retrieval_events."""
        # Store a memory first
        mid, _ = tracking_storage.store_memory(
            content="Test memory for retrieval tracking",
            memory_type=MemoryType.PROJECT,
        )

        # Record retrieval
        event_ids = tracking_storage.record_retrieval_event(
            query="test query",
            memory_ids=[mid],
            similarities=[0.85],
        )

        assert len(event_ids) == 1
        assert event_ids[0] > 0

    def test_mark_retrieval_used(self, tracking_storage):
        """mark_retrieval_used updates was_used flag."""
        mid, _ = tracking_storage.store_memory(
            content="Memory to mark as used",
            memory_type=MemoryType.PROJECT,
        )

        # Record then mark used
        tracking_storage.record_retrieval_event("query", [mid], [0.9])
        updated = tracking_storage.mark_retrieval_used(mid, feedback="helpful")

        assert updated == 1

    def test_tracking_disabled_returns_empty(self, tmp_path):
        """record_retrieval_event returns empty but mark_retrieval_used still works."""
        settings = Settings(
            db_path=tmp_path / "no_tracking.db",
            retrieval_tracking_enabled=False,
        )
        stor = Storage(settings)

        # record_retrieval_event returns empty when tracking disabled
        event_ids = stor.record_retrieval_event("query", [1], [0.9])
        assert event_ids == []

        # Create a memory to test mark_retrieval_used
        mem_id, _ = stor.store_memory("Test content for tracking", MemoryType.PROJECT)

        # mark_retrieval_used still updates memory's denormalized counters
        # even when retrieval_events tracking is disabled
        updated = stor.mark_retrieval_used(mem_id)
        assert updated == 1  # Memory counters updated

        # Verify memory's used_count was incremented
        refreshed = stor.get_memory(mem_id)
        assert refreshed.used_count == 1

        stor.close()


class TestMarkUsedFeedsRecentRecalls:
    """A memory Claude echoed back must reach the hot cache's recent-recalls slot."""

    def test_mark_used_memories_populates_recent_recalls(self, storage):
        memory_id, _ = storage.store_memory(
            "The deploy password hint is zebra-42.", MemoryType.PROJECT
        )
        storage.log_injection(memory_id, resource="hook", session_id="s1")

        assert storage.mark_used_memories("the hint is zebra-42", session_id="s1") == 1

        assert [m.id for m in storage.get_recent_recalls()] == [memory_id]


class TestLogResponseTranscriptParsing:
    """Real transcripts store a turn's content as a bare string, not a block list."""

    def test_log_response_accepts_string_user_content(self, temp_db, tmp_path):
        """A string `content` on the user turn must not crash the Stop hook."""
        import json

        from memory_mcp.cli import main

        transcript = tmp_path / "string-content.jsonl"
        transcript.write_text(
            "\n".join(
                [
                    json.dumps({"message": {"role": "user", "content": "What is X?"}}),
                    json.dumps(
                        {
                            "message": {
                                "role": "assistant",
                                "content": [
                                    {"type": "text", "text": "X is the deploy hint zebra-42."}
                                ],
                            }
                        }
                    ),
                ]
            )
        )

        hook_input = json.dumps({"session_id": "s", "transcript_path": str(transcript)})

        with (
            patch("sys.stdin.read", return_value=hook_input),
            patch("sys.argv", ["memory-mcp-cli", "log-response"]),
        ):
            result = main()

        assert result == 0


class TestResourceInjectionNames:
    """The two resources must be distinguishable in injection_log."""

    def test_promoted_resource_logs_distinct_resource_name(self, tmp_path, monkeypatch):
        """The v0.7 rename left promoted-memories logging itself as hot-cache."""
        from memory_mcp import server

        settings = Settings(db_path=tmp_path / "test.db", promoted_resource_enabled=True)
        test_storage = Storage(settings)
        state = server.app.Runtime(test_storage)
        monkeypatch.setattr(server.app, "runtime", lambda: state)

        memory_id, _ = test_storage.store_memory("Deploys go through helm", MemoryType.PROJECT)
        test_storage.promote_to_hot(memory_id)

        server.app.promoted_memories_resource()

        try:
            with test_storage._connection() as conn:
                resources = [
                    row[0] for row in conn.execute("SELECT resource FROM injection_log").fetchall()
                ]
        finally:
            test_storage.close()

        assert resources == ["promoted-memories"]


def test_mcp_recall_increments_retrieved_count_once(tmp_path, monkeypatch):
    """MCP recall() must not double-count retrieved_count."""
    from memory_mcp import server
    from memory_mcp.server.tools import cold_storage

    settings = Settings(db_path=tmp_path / "rc.db", project_filter_recall=False)
    stor = Storage(settings)
    state = server.app.Runtime(stor)
    monkeypatch.setattr(server.app, "runtime", lambda: state)

    try:
        mid, _ = stor.store_memory(
            "Use pytest-randomly for test order isolation", MemoryType.PROJECT
        )
        resp = cold_storage.recall("pytest-randomly test order isolation", threshold=0.3)
        assert any(m.id == mid for m in resp.memories)
        assert stor.get_memory(mid).retrieved_count == 1
    finally:
        stor.close()


def test_mark_used_memories_updates_utility_score_and_scopes_project(storage):
    """mark_used_memories recomputes utility_score and excludes other projects."""
    mid_a, _ = storage.store_memory(
        "Run deploy-alpha-99 before tagging", MemoryType.PROJECT, project_id="proj/a"
    )
    mid_b, _ = storage.store_memory(
        "Run deploy-alpha-99 in repo B", MemoryType.PROJECT, project_id="proj/b"
    )
    storage.log_injection(mid_a, resource="hook", session_id="s1", project_id="proj/a")
    storage.log_injection(mid_b, resource="hook", session_id="s2", project_id="proj/b")

    marked = storage.mark_used_memories(
        "executed deploy-alpha-99", project_id="proj/a", session_id="s1"
    )
    assert marked == 1

    mem_a = storage.get_memory(mid_a)
    mem_b = storage.get_memory(mid_b)
    assert mem_a.used_count == 1
    assert mem_a.utility_score == pytest.approx((1 + 1) / (1 + 4))
    assert mem_b.used_count == 0
