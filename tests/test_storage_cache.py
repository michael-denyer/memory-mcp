"""Tests for memory cache."""

import tempfile
from pathlib import Path

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    HotCacheMetrics,
    MemoryType,
    PromotionSource,
    Storage,
)


class TestHotCacheMetrics:
    """Tests for hot cache observability metrics."""

    def test_initial_metrics_are_zero(self, storage):
        """Metrics should start at zero."""
        metrics = storage.get_hot_cache_metrics()
        assert metrics.hits == 0
        assert metrics.misses == 0
        assert metrics.evictions == 0
        assert metrics.promotions == 0

    def test_record_hit(self, storage):
        """record_hot_cache_hit should increment hits."""
        storage.record_hot_cache_hit()
        storage.record_hot_cache_hit()
        metrics = storage.get_hot_cache_metrics()
        assert metrics.hits == 2

    def test_record_miss(self, storage):
        """record_hot_cache_miss should increment misses."""
        storage.record_hot_cache_miss()
        metrics = storage.get_hot_cache_metrics()
        assert metrics.misses == 1

    def test_promotion_increments_metric(self, storage):
        """Promoting to hot cache should increment promotions."""
        memory_id, _ = storage.store_memory("Test content", MemoryType.PROJECT)
        storage.promote_to_hot(memory_id)
        metrics = storage.get_hot_cache_metrics()
        assert metrics.promotions == 1

    def test_eviction_increments_metric(self, tmp_path):
        """Evicting from hot cache should increment evictions."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            promoted_max_items=2,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)

        # Fill hot cache
        id1, _ = stor.store_memory("Content 1", MemoryType.PROJECT)
        id2, _ = stor.store_memory("Content 2", MemoryType.PROJECT)
        stor.promote_to_hot(id1)
        stor.promote_to_hot(id2)

        # Add third item, triggering eviction
        id3, _ = stor.store_memory("Content 3", MemoryType.PROJECT)
        stor.promote_to_hot(id3)

        metrics = stor.get_hot_cache_metrics()
        assert metrics.evictions == 1
        assert metrics.promotions == 3
        stor.close()

    def test_get_hot_cache_stats(self, storage):
        """get_hot_cache_stats should return comprehensive stats."""
        memory_id, _ = storage.store_memory("Test content", MemoryType.PROJECT)
        storage.promote_to_hot(memory_id)
        storage.record_hot_cache_hit()

        stats = storage.get_hot_cache_stats()
        assert stats["current_count"] == 1
        assert stats["max_items"] == storage.settings.promoted_max_items
        assert stats["hits"] == 1
        assert stats["promotions"] == 1
        assert "avg_hot_score" in stats
        assert stats["pinned_count"] == 0

    def test_metrics_to_dict(self):
        """HotCacheMetrics.to_dict should return correct dict."""
        metrics = HotCacheMetrics(hits=5, misses=2, evictions=1, promotions=3)
        d = metrics.to_dict()
        assert d == {"hits": 5, "misses": 2, "evictions": 1, "promotions": 3}

    def test_hot_memories_ordered_by_session_recency(self, storage):
        """get_hot_memories should order by last_used_at (session recency) first."""
        # Create and promote memories
        id1, _ = storage.store_memory("Memory 1 (never used)", MemoryType.PROJECT)
        id2, _ = storage.store_memory("Memory 2 (used recently)", MemoryType.PROJECT)
        id3, _ = storage.store_memory("Memory 3 (used earlier)", MemoryType.PROJECT)

        storage.promote_to_hot(id1)
        storage.promote_to_hot(id2)
        storage.promote_to_hot(id3)

        # Mark id3 as used first, then id2
        storage.mark_retrieval_used(id3)
        import time

        time.sleep(0.01)  # Ensure different timestamp
        storage.mark_retrieval_used(id2)

        # Get hot memories - should be ordered by last_used_at descending
        hot = storage.get_hot_memories()
        ids = [m.id for m in hot]

        # id2 used most recently should be first, then id3, then id1 (never used)
        assert ids.index(id2) < ids.index(id3)
        assert ids.index(id3) < ids.index(id1)

    def test_hot_memories_uses_decayed_trust_for_ordering(self, storage):
        """get_hot_memories should use decayed trust, not raw trust for tie-breaking."""
        # Create and promote memories with same last_used_at (None)
        id1, _ = storage.store_memory("Memory 1 (fresh, lower trust)", MemoryType.PROJECT)
        id2, _ = storage.store_memory("Memory 2 (stale, high trust)", MemoryType.PROJECT)

        storage.promote_to_hot(id1)
        storage.promote_to_hot(id2)

        # Give id2 high raw trust
        with storage.transaction() as conn:
            conn.execute("UPDATE memories SET trust_score = 1.0 WHERE id = ?", (id2,))

        # Make id2 stale by backdating last_accessed_at
        with storage.transaction() as conn:
            conn.execute(
                "UPDATE memories SET last_accessed_at = datetime('now', '-180 days') WHERE id = ?",
                (id2,),
            )
            # Keep id1 fresh
            conn.execute(
                "UPDATE memories SET last_accessed_at = datetime('now') WHERE id = ?",
                (id1,),
            )

        hot = storage.get_hot_memories()
        ids = [m.id for m in hot]

        # id1 (fresh) should rank higher than id2 (stale, even with high raw trust)
        # because decayed trust penalizes staleness
        assert ids.index(id1) < ids.index(id2)

    def test_metrics_persist_across_restarts(self, tmp_path):
        """Hot cache metrics should persist across Storage restarts."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
        )

        # First storage instance - accumulate some metrics
        stor1 = Storage(settings)
        memory_id, _ = stor1.store_memory("Test content", MemoryType.PROJECT)
        stor1.promote_to_hot(memory_id)
        stor1.record_hot_cache_hit()
        stor1.record_hot_cache_hit()
        stor1.record_hot_cache_miss()

        metrics1 = stor1.get_hot_cache_metrics()
        assert metrics1.promotions == 1
        assert metrics1.hits == 2
        assert metrics1.misses == 1
        stor1.close()

        # Second storage instance - should load persisted metrics
        stor2 = Storage(settings)
        metrics2 = stor2.get_hot_cache_metrics()

        assert metrics2.promotions == 1
        assert metrics2.hits == 2
        assert metrics2.misses == 1
        assert metrics2.evictions == 0
        stor2.close()


class TestPredictiveCache:
    """Tests for predictive hot cache warming."""

    @pytest.fixture
    def predictive_storage(self, tmp_path):
        """Create storage with predictive caching enabled."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            predictive_cache_enabled=True,
            prediction_threshold=0.3,
            max_predictions=3,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    @pytest.fixture
    def non_predictive_storage(self, tmp_path):
        """Create storage with predictive caching disabled."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            predictive_cache_enabled=False,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_record_access_sequence_creates_pattern(self, predictive_storage):
        """record_access_sequence creates access pattern entries."""
        mid1, _ = predictive_storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Memory B", MemoryType.PROJECT)

        predictive_storage.record_access_sequence(mid1, mid2)

        patterns = predictive_storage.get_access_patterns(mid1)
        assert len(patterns) == 1
        assert patterns[0].to_memory_id == mid2
        assert patterns[0].count == 1

    def test_record_access_sequence_increments_count(self, predictive_storage):
        """Repeated sequences increment count."""
        mid1, _ = predictive_storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Memory B", MemoryType.PROJECT)

        predictive_storage.record_access_sequence(mid1, mid2)
        predictive_storage.record_access_sequence(mid1, mid2)
        predictive_storage.record_access_sequence(mid1, mid2)

        patterns = predictive_storage.get_access_patterns(mid1)
        assert patterns[0].count == 3

    def test_record_access_sequence_disabled_noop(self, non_predictive_storage):
        """record_access_sequence does nothing when disabled."""
        mid1, _ = non_predictive_storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = non_predictive_storage.store_memory("Memory B", MemoryType.PROJECT)

        non_predictive_storage.record_access_sequence(mid1, mid2)

        patterns = non_predictive_storage.get_access_patterns(mid1)
        assert len(patterns) == 0

    def test_get_access_patterns_calculates_probability(self, predictive_storage):
        """get_access_patterns returns correct probabilities."""
        mid1, _ = predictive_storage.store_memory("Source", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Target A", MemoryType.PROJECT)
        mid3, _ = predictive_storage.store_memory("Target B", MemoryType.PROJECT)

        # Create pattern: mid1 -> mid2 (3 times), mid1 -> mid3 (1 time)
        for _ in range(3):
            predictive_storage.record_access_sequence(mid1, mid2)
        predictive_storage.record_access_sequence(mid1, mid3)

        patterns = predictive_storage.get_access_patterns(mid1)

        assert len(patterns) == 2
        # mid2 should have probability 0.75 (3/4)
        mid2_pattern = next(p for p in patterns if p.to_memory_id == mid2)
        assert mid2_pattern.probability == 0.75
        # mid3 should have probability 0.25 (1/4)
        mid3_pattern = next(p for p in patterns if p.to_memory_id == mid3)
        assert mid3_pattern.probability == 0.25

    def test_predict_next_memories_returns_predictions(self, predictive_storage):
        """predict_next_memories returns predicted memories."""
        mid1, _ = predictive_storage.store_memory("Source memory", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Target memory", MemoryType.PROJECT)

        # Create high-frequency pattern
        for _ in range(5):
            predictive_storage.record_access_sequence(mid1, mid2)

        predictions = predictive_storage.predict_next_memories(mid1)

        assert len(predictions) == 1
        assert predictions[0].memory.id == mid2
        assert predictions[0].probability == 1.0

    def test_predict_next_memories_respects_threshold(self, predictive_storage):
        """Predictions below threshold are not returned."""
        mid1, _ = predictive_storage.store_memory("Source", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Target A", MemoryType.PROJECT)
        mid3, _ = predictive_storage.store_memory("Target B", MemoryType.PROJECT)

        # mid2 has 80% probability, mid3 has 20%
        for _ in range(4):
            predictive_storage.record_access_sequence(mid1, mid2)
        predictive_storage.record_access_sequence(mid1, mid3)

        # With 0.3 threshold, only mid2 should be returned
        predictions = predictive_storage.predict_next_memories(mid1, threshold=0.3)

        assert len(predictions) == 1
        assert predictions[0].memory.id == mid2

    def test_warm_predicted_cache_promotes_memories(self, predictive_storage):
        """warm_predicted_cache promotes predicted memories."""
        mid1, _ = predictive_storage.store_memory("Source", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Target", MemoryType.PROJECT)

        for _ in range(5):
            predictive_storage.record_access_sequence(mid1, mid2)

        promoted = predictive_storage.warm_predicted_cache(mid1)

        assert mid2 in promoted
        # Verify it's now hot
        memory = predictive_storage.get_memory(mid2)
        assert memory.is_hot is True
        assert memory.promotion_source == PromotionSource.PREDICTED

    def test_warm_predicted_cache_skips_already_hot(self, predictive_storage):
        """warm_predicted_cache doesn't re-promote hot memories."""
        mid1, _ = predictive_storage.store_memory("Source", MemoryType.PROJECT)
        mid2, _ = predictive_storage.store_memory("Target", MemoryType.PROJECT)

        # Make mid2 hot first
        predictive_storage.promote_to_hot(mid2)

        for _ in range(5):
            predictive_storage.record_access_sequence(mid1, mid2)

        promoted = predictive_storage.warm_predicted_cache(mid1)

        assert mid2 not in promoted  # Already hot

    def test_schema_version_is_current(self, predictive_storage):
        """Schema version should match SCHEMA_VERSION after migration."""
        from memory_mcp.migrations import SCHEMA_VERSION

        version = predictive_storage.get_schema_version()
        assert version == SCHEMA_VERSION

    def test_access_sequences_table_exists(self, predictive_storage):
        """access_sequences table should exist."""
        with predictive_storage._connection() as conn:
            result = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='access_sequences'"
            ).fetchone()
            assert result is not None

    def test_recall_records_access_sequences_when_enabled(self, predictive_storage):
        """recall() records access sequences for predictive cache when enabled."""
        # Store memories with distinct content
        mid1, _ = predictive_storage.store_memory(
            "First memory about authentication", MemoryType.PROJECT
        )
        mid2, _ = predictive_storage.store_memory(
            "Second memory about authentication tokens", MemoryType.PROJECT
        )
        mid3, _ = predictive_storage.store_memory(
            "Third memory about authentication JWT", MemoryType.PROJECT
        )

        # Do a recall that returns multiple results
        result = predictive_storage.recall("authentication", limit=3, threshold=0.0)

        # Should have at least 2 results to record sequences
        if len(result.memories) >= 2:
            # Check that access sequences were recorded
            first_id = result.memories[0].id
            patterns = predictive_storage.get_access_patterns(first_id)
            assert len(patterns) >= 1, "Access sequences should be recorded during recall"

    def test_recall_no_sequences_when_disabled(self, non_predictive_storage):
        """recall() does not record access sequences when predictive cache is disabled."""
        mid1, _ = non_predictive_storage.store_memory("Memory about testing", MemoryType.PROJECT)
        mid2, _ = non_predictive_storage.store_memory(
            "Memory about testing frameworks", MemoryType.PROJECT
        )

        result = non_predictive_storage.recall("testing", limit=2, threshold=0.0)

        if len(result.memories) >= 2:
            first_id = result.memories[0].id
            patterns = non_predictive_storage.get_access_patterns(first_id)
            assert len(patterns) == 0, "No sequences when predictive cache disabled"


class TestHotCache:
    """Tests for hot cache resource functionality."""

    def test_get_hot_cache_empty_when_disabled(self, tmp_path):
        """Hot cache returns empty list when disabled."""
        settings = Settings(
            db_path=tmp_path / "ws.db",
            hot_cache_enabled=False,
        )
        stor = Storage(settings)
        try:
            result = stor.get_hot_cache()
            assert result == []
        finally:
            stor.close()

    def test_get_hot_cache_includes_hot_memories(self, tmp_path):
        """Hot cache includes promoted memories when no recent recalls."""
        settings = Settings(
            db_path=tmp_path / "ws.db",
            hot_cache_enabled=True,
            hot_cache_max_items=10,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        try:
            # Create and promote a memory
            mid, _ = stor.store_memory(
                content="Hot memory content for hot cache",
                memory_type=MemoryType.PROJECT,
            )
            stor.promote_to_hot(mid)

            hot_cache = stor.get_hot_cache()
            assert len(hot_cache) >= 1
            assert any(m.id == mid for m in hot_cache)
        finally:
            stor.close()

    def test_get_recent_recalls_empty(self, tmp_path):
        """Recent recalls returns empty when no retrieval events."""
        settings = Settings(
            db_path=tmp_path / "ws.db",
            retrieval_tracking_enabled=True,
        )
        stor = Storage(settings)
        try:
            result = stor.get_recent_recalls(limit=5)
            assert result == []
        finally:
            stor.close()

    def test_get_recent_recalls_with_used_events(self, tmp_path):
        """Recent recalls returns memories marked as used."""
        settings = Settings(
            db_path=tmp_path / "ws.db",
            retrieval_tracking_enabled=True,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        try:
            # Create memories
            mid1, _ = stor.store_memory(
                content="Memory one for recall test",
                memory_type=MemoryType.PROJECT,
            )
            mid2, _ = stor.store_memory(
                content="Memory two for recall test",
                memory_type=MemoryType.PROJECT,
            )

            # Record retrieval events
            stor.record_retrieval_event("test query", [mid1, mid2], [0.9, 0.8])

            # Mark one as used
            stor.mark_retrieval_used(mid1, query="test query")

            # Get recent recalls - should only include used ones
            recent = stor.get_recent_recalls(limit=5)
            assert len(recent) == 1
            assert recent[0].id == mid1
        finally:
            stor.close()

    def test_hot_cache_respects_max_items(self, tmp_path):
        """Hot cache caps at max_items setting."""
        settings = Settings(
            db_path=tmp_path / "ws.db",
            hot_cache_enabled=True,
            hot_cache_max_items=3,
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        try:
            # Create and promote more memories than max
            for i in range(5):
                mid, _ = stor.store_memory(
                    content=f"Hot cache memory {i}",
                    memory_type=MemoryType.PROJECT,
                )
                stor.promote_to_hot(mid)

            hot_cache = stor.get_hot_cache()
            assert len(hot_cache) <= 3
        finally:
            stor.close()


class TestHotCacheProjectFilter:
    """The hook injects into one project, so the hot cache has to know which."""

    def test_get_hot_cache_filters_by_project(self, storage):
        in_project, _ = storage.store_memory(
            "Project a deploys with helm", MemoryType.PROJECT, project_id="a"
        )
        other_project, _ = storage.store_memory(
            "Project b deploys with ansible", MemoryType.PROJECT, project_id="b"
        )
        global_memory, _ = storage.store_memory("Always run the linter", MemoryType.PROJECT)
        for memory_id in (in_project, other_project, global_memory):
            storage.promote_to_hot(memory_id)

        visible = {m.id for m in storage.get_hot_cache(project_id="a")}

        assert visible == {in_project, global_memory}


class TestHotCacheLRU:
    """Tests for MemoryMCP-zpg: Hot cache LRU policy with score-based eviction."""

    def test_hot_score_computed(self, storage):
        """Hot score should be computed for memories."""
        mid, _ = storage.store_memory("Score test", MemoryType.PROJECT)
        storage.promote_to_hot(mid)
        mem = storage.get_memory(mid)
        assert mem.hot_score is not None
        # New memory has access_count=0 and no last_accessed_at, so score is 0
        assert mem.hot_score == 0.0

        # After accessing, score should increase
        storage.update_access(mid)
        mem = storage.get_memory(mid)
        assert mem.hot_score > 0

    def test_eviction_removes_lowest_score(self):
        """When hot cache is full, lowest-scoring item should be evicted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Small hot cache for testing
            settings = Settings(
                db_path=Path(tmpdir) / "lru.db",
                promoted_max_items=3,
                semantic_dedup_enabled=False,
            )
            storage = Storage(settings)

            # Create 3 memories and promote them
            ids = []
            for i in range(3):
                mid, _ = storage.store_memory(f"Content {i}", MemoryType.PROJECT)
                ids.append(mid)
                storage.promote_to_hot(mid)

            # All 3 should be hot
            assert len(storage.get_hot_memories()) == 3

            # Access first memory multiple times to boost its score
            for _ in range(5):
                storage.update_access(ids[0])

            # Add 4th memory - should evict lowest score (not ids[0])
            mid4, _ = storage.store_memory("Content 4", MemoryType.PROJECT)
            storage.promote_to_hot(mid4)

            hot_mems = storage.get_hot_memories()
            assert len(hot_mems) == 3
            hot_ids = {m.id for m in hot_mems}

            # First memory should still be hot (highest access count)
            assert ids[0] in hot_ids
            # Fourth memory should be hot (just added)
            assert mid4 in hot_ids

            storage.close()

    def test_pinned_memory_not_evicted(self):
        """Pinned memories should not be evicted even with low scores."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                db_path=Path(tmpdir) / "pin.db",
                promoted_max_items=2,
                semantic_dedup_enabled=False,
            )
            storage = Storage(settings)

            # Create 2 memories and promote them
            mid1, _ = storage.store_memory("Pinned content", MemoryType.PROJECT)
            mid2, _ = storage.store_memory("Normal content", MemoryType.PROJECT)
            storage.promote_to_hot(mid1)
            storage.promote_to_hot(mid2)

            # Pin the first one
            storage.pin_memory(mid1)
            mem1 = storage.get_memory(mid1)
            assert mem1.is_pinned

            # Boost second memory's score
            for _ in range(10):
                storage.update_access(mid2)

            # Try to add third - should evict mid2 (not pinned) even though
            # mid1 has lower score
            mid3, _ = storage.store_memory("Third content", MemoryType.PROJECT)
            storage.promote_to_hot(mid3)

            hot_mems = storage.get_hot_memories()
            hot_ids = {m.id for m in hot_mems}

            # Pinned memory should still be hot
            assert mid1 in hot_ids
            # New memory should be hot
            assert mid3 in hot_ids
            # Mid2 was evicted despite higher score (only non-pinned option)
            assert mid2 not in hot_ids

            storage.close()

    def test_all_pinned_blocks_promotion(self):
        """Cannot promote when cache full and all items pinned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                db_path=Path(tmpdir) / "allpin.db",
                promoted_max_items=2,
                semantic_dedup_enabled=False,
            )
            storage = Storage(settings)

            # Fill cache with pinned memories
            mid1, _ = storage.store_memory("Pinned 1", MemoryType.PROJECT)
            mid2, _ = storage.store_memory("Pinned 2", MemoryType.PROJECT)
            storage.promote_to_hot(mid1, pin=True)
            storage.promote_to_hot(mid2, pin=True)

            # Try to add third
            mid3, _ = storage.store_memory("Cannot promote", MemoryType.PROJECT)
            result = storage.promote_to_hot(mid3)

            # Should fail
            assert result is False
            assert not storage.get_memory(mid3).is_hot

            storage.close()

    def test_unpin_allows_eviction(self):
        """Unpinning a memory makes it eligible for eviction."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(db_path=Path(tmpdir) / "unpin.db", promoted_max_items=2)
            storage = Storage(settings)

            # Fill cache with pinned memories
            mid1, _ = storage.store_memory("To unpin", MemoryType.PROJECT)
            mid2, _ = storage.store_memory("Stays pinned", MemoryType.PROJECT)
            storage.promote_to_hot(mid1, pin=True)
            storage.promote_to_hot(mid2, pin=True)

            # Unpin first memory
            storage.unpin_memory(mid1)
            assert not storage.get_memory(mid1).is_pinned

            # Now promotion should work
            mid3, _ = storage.store_memory("Can promote now", MemoryType.PROJECT)
            result = storage.promote_to_hot(mid3)
            assert result is True

            hot_ids = {m.id for m in storage.get_hot_memories()}
            assert mid2 in hot_ids  # Still pinned
            assert mid3 in hot_ids  # Newly promoted
            assert mid1 not in hot_ids  # Evicted (was unpinned)

            storage.close()

    def test_promotion_source_tracked(self, storage):
        """Promotion source should be tracked."""
        from memory_mcp.storage import PromotionSource

        mid, _ = storage.store_memory("Track source", MemoryType.PROJECT)

        # Manual promotion (default)
        storage.promote_to_hot(mid)
        mem = storage.get_memory(mid)
        assert mem.promotion_source == PromotionSource.MANUAL

        # Demote and re-promote with different source
        storage.demote_from_hot(mid)
        storage.promote_to_hot(mid, promotion_source=PromotionSource.AUTO_THRESHOLD)
        mem = storage.get_memory(mid)
        assert mem.promotion_source == PromotionSource.AUTO_THRESHOLD

    def test_hot_memories_ordered_by_score(self, storage):
        """get_hot_memories should return memories ordered by hot_score desc."""
        # Create 3 memories with different access patterns
        ids = []
        for i in range(3):
            mid, _ = storage.store_memory(f"Ordered {i}", MemoryType.PROJECT)
            ids.append(mid)
            storage.promote_to_hot(mid)

        # Boost scores differently
        for _ in range(10):
            storage.update_access(ids[0])  # Highest
        for _ in range(5):
            storage.update_access(ids[1])  # Middle
        # ids[2] has lowest score

        hot_mems = storage.get_hot_memories()
        scores = [m.hot_score for m in hot_mems]

        # Should be descending order
        assert scores == sorted(scores, reverse=True)
        # First should be highest scorer
        assert hot_mems[0].id == ids[0]


def test_get_hot_cache_isolates_recent_recalls_and_predictions_by_project(storage):
    """Recent recalls and Markov predictions must not leak across projects."""
    a1, _ = storage.store_memory("Alpha primary service", MemoryType.PROJECT, project_id="proj/a")
    b1, _ = storage.store_memory("Beta primary service", MemoryType.PROJECT, project_id="proj/b")
    b2, _ = storage.store_memory("Beta secondary service", MemoryType.PROJECT, project_id="proj/b")

    storage.record_retrieval_event("q", [b1], [0.9])
    storage.mark_retrieval_used(b1)
    storage.record_access_sequence(a1, b2)
    storage.record_retrieval_event("q2", [a1], [0.9])
    storage.mark_retrieval_used(a1)

    visible_a = {m.id for m in storage.get_hot_cache(project_id="proj/a")}
    assert a1 in visible_a
    assert b1 not in visible_a
    assert b2 not in visible_a


def test_hot_cache_metrics_atomic_across_storage_instances(tmp_path):
    """Two Storage handles on the same DB must not overwrite each other's metrics."""
    db = tmp_path / "shared.db"
    s1 = Storage(Settings(db_path=db))
    s2 = Storage(Settings(db_path=db))
    try:
        s1.record_hot_cache_hit()
        s2.record_hot_cache_hit()
        s1.record_hot_cache_miss()
        s2.record_hot_cache_hit()

        metrics = s1.get_hot_cache_metrics()
        assert metrics.hits == 3
        assert metrics.misses == 1
    finally:
        s1.close()
        s2.close()
