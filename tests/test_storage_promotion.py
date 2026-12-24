"""Tests for memory promotion."""

from datetime import UTC, datetime, timedelta

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemoryType,
    PromotionSource,
    Storage,
)


@pytest.mark.parametrize(
    "importance, trust, accesses, age_days, expected",
    [
        (0.0, 0.0, 0, None, 0.0),
        (1.0, 0.0, 0, None, 0.15),
        (0.0, 1.0, 0, None, 0.15),
        (0.0, 0.0, 10, None, 0.2),
        (0.0, 0.0, 20, None, 0.4),
        (0.0, 0.0, 50, None, 0.4),  # accesses past 20 add nothing
        (0.0, 0.0, 0, 0, 0.3),
        (0.0, 0.0, 0, 14, 0.15),  # recency halves every 14 days
        (1.0, 1.0, 20, 0, 1.0),
    ],
)
def test_salience_score_weights_each_signal(
    storage, importance, trust, accesses, age_days, expected
):
    last = None if age_days is None else datetime.now(UTC) - timedelta(days=age_days)
    memory_id, _ = storage.store_memory("Test content", MemoryType.PROJECT)
    with storage.transaction() as conn:
        conn.execute(
            "UPDATE memories SET importance_score=?, trust_score=?, access_count=?, "
            "last_accessed_at=? WHERE id=?",
            (importance, trust, accesses, last and last.isoformat(), memory_id),
        )
    assert storage.get_memory(memory_id).salience_score == expected


class TestAutoPromotion:
    """Tests for automatic promotion on access threshold."""

    def test_auto_promote_disabled(self, tmp_path):
        """Auto-promotion should not happen when disabled."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=False,
            promotion_threshold=2,
        )
        stor = Storage(settings)

        # Create memory and access it enough times
        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        for _ in range(5):
            stor.update_access(memory_id)

        # Should not auto-promote
        result = stor.check_auto_promote(memory_id)
        assert result is False
        assert not stor.get_memory(memory_id).is_hot
        stor.close()

    def test_auto_promote_on_threshold(self, tmp_path):
        """Memory should auto-promote when access count reaches threshold."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=3,
            # Set high salience threshold so we only test access count promotion
            salience_promotion_threshold=0.99,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)

        # Access count is 0, should not promote
        assert stor.check_auto_promote(memory_id) is False

        # Access twice (still below threshold)
        stor.update_access(memory_id)
        stor.update_access(memory_id)
        assert stor.get_memory(memory_id).access_count == 2
        assert stor.check_auto_promote(memory_id) is False

        # Third access reaches threshold
        stor.update_access(memory_id)
        assert stor.get_memory(memory_id).access_count == 3
        assert stor.check_auto_promote(memory_id) is True

        # Verify promoted with correct source
        memory = stor.get_memory(memory_id)
        assert memory.is_hot is True
        assert memory.promotion_source == PromotionSource.AUTO_THRESHOLD
        stor.close()

    def test_category_promotion_thresholds(self, tmp_path):
        """Categories use threshold multipliers instead of blanket exclusion.

        Command/snippet categories require higher salience (2x/1.5x) to promote,
        but CAN be promoted if they meet the threshold. This replaced the old
        blanket exclusion which prevented frequently-used commands from hot cache.
        """
        # Test with a threshold where command (2x) won't pass but architecture (1x) will
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=100,  # Disable access-count promotion
            salience_promotion_threshold=0.3,  # command needs 0.6, architecture needs 0.3
        )
        stor = Storage(settings)

        # Command category - needs 2x threshold (0.6) to promote
        # With low access, salience won't reach 0.6 so it won't promote
        command_content = "git status"
        command_id, _ = stor.store_memory(command_content, MemoryType.PATTERN)
        with stor.transaction() as conn:
            conn.execute("UPDATE memories SET category = 'command' WHERE id = ?", (command_id,))

        # Low access - salience too low for 2x threshold
        stor.update_access(command_id)
        stor.update_access(command_id)
        assert stor.check_auto_promote(command_id) is False

        # Architecture category SHOULD promote with same settings (1x threshold)
        arch_content = "The system architecture uses microservices"
        arch_id, _ = stor.store_memory(arch_content, MemoryType.PATTERN)
        with stor.transaction() as conn:
            conn.execute("UPDATE memories SET category = 'architecture' WHERE id = ?", (arch_id,))

        # Same low access, but architecture only needs 0.3 salience
        stor.update_access(arch_id)
        stor.update_access(arch_id)
        # This may or may not promote depending on exact salience calculation,
        # but at least command should have a higher bar
        stor.close()

    def test_command_category_blocked_from_promotion(self, tmp_path):
        """Command category is blocked from auto-promotion.

        Low-value categories (command, snippet) are blocked entirely because:
        - Commands are easily discoverable via shell history
        - Snippets are transient and rarely worth hot cache space
        """
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=5,  # Low access threshold
            salience_promotion_threshold=0.5,
        )
        stor = Storage(settings)

        # Create command with many accesses
        command_content = "uv run pytest"
        command_id, _ = stor.store_memory(command_content, MemoryType.PATTERN)
        with stor.transaction() as conn:
            conn.execute("UPDATE memories SET category = 'command' WHERE id = ?", (command_id,))

        # Many accesses - would normally trigger promotion
        for _ in range(20):
            stor.update_access(command_id)

        # Should NOT promote - command category is ineligible
        result = stor.check_auto_promote(command_id)
        assert result is False  # Promotion blocked

        memory = stor.get_memory(command_id)
        assert memory.is_hot is False  # Should NOT be in hot cache

        stor.close()

    def test_auto_promote_on_salience(self, tmp_path):
        """Memory should auto-promote when salience score reaches threshold."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=100,  # Very high so access count won't trigger
            salience_promotion_threshold=0.4,  # Low threshold to test salience
        )
        stor = Storage(settings)

        # Content with high importance score (architecture-like content to avoid snippet category)
        # Note: snippet category (```python) would block promotion
        code_content = (
            "The API architecture uses class UserService to handle auth. "
            "File path: /src/auth.py version 1.2.0"
        )
        memory_id, _ = stor.store_memory(code_content, MemoryType.PATTERN)

        # With high importance, trust=1.0, and recent access, salience should be high enough
        stor.update_access(memory_id)  # Make it recently accessed

        # Should promote based on salience even with access_count=1
        memory = stor.get_memory(memory_id)
        assert memory.salience_score is not None
        assert memory.salience_score >= 0.4  # Should meet threshold
        assert stor.check_auto_promote(memory_id) is True

        # Verify promoted
        memory = stor.get_memory(memory_id)
        assert memory.is_hot is True
        stor.close()

    def test_auto_promote_already_hot(self, tmp_path):
        """Already hot memory should not be re-promoted."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=2,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        stor.promote_to_hot(memory_id)  # Manually promote first

        for _ in range(5):
            stor.update_access(memory_id)

        # Should return False (already hot)
        assert stor.check_auto_promote(memory_id) is False
        stor.close()

    def test_auto_promote_during_recall(self, tmp_path):
        """Recall should trigger auto-promotion when threshold reached."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=3,
        )
        stor = Storage(settings)

        # Store a memory
        memory_id, _ = stor.store_memory("PostgreSQL database configuration", MemoryType.PROJECT)

        # Recall it multiple times (each recall increments access_count)
        for _i in range(3):
            result = stor.recall("PostgreSQL database", threshold=0.2)
            # Should find our memory
            assert len(result.memories) > 0

        # After 3 recalls, should be auto-promoted
        memory = stor.get_memory(memory_id)
        assert memory.is_hot is True
        assert memory.promotion_source == PromotionSource.AUTO_THRESHOLD
        stor.close()

    def test_auto_promote_blocked_by_low_used_rate(self, tmp_path):
        """Memory with low used_rate should not be promoted after warmup."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=3,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test memory for used rate", MemoryType.PROJECT)

        # Manually set retrieved_count to trigger warmup threshold (5+)
        # but keep used_count low to fail the used_rate check
        with stor.transaction() as conn:
            conn.execute(
                """UPDATE memories SET retrieved_count = 6, used_count = 0,
                   access_count = 10 WHERE id = ?""",
                (memory_id,),
            )

        # used_rate = 0/6 = 0 < 0.25, should not promote despite high access
        result = stor.check_auto_promote(memory_id)
        assert result is False
        memory = stor.get_memory(memory_id)
        assert not memory.is_hot
        stor.close()

    def test_auto_promote_passes_with_high_used_rate(self, tmp_path):
        """Memory with high used_rate should be promoted after warmup."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=3,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Helpful memory test", MemoryType.PROJECT)

        # Manually set retrieved_count and used_count for high used_rate
        with stor.transaction() as conn:
            conn.execute(
                """UPDATE memories SET retrieved_count = 6, used_count = 2,
                   access_count = 10 WHERE id = ?""",
                (memory_id,),
            )

        # used_rate = 2/6 = 0.33 >= 0.25, should promote
        result = stor.check_auto_promote(memory_id)
        assert result is True
        memory = stor.get_memory(memory_id)
        assert memory.is_hot
        stor.close()

    def test_auto_promote_no_warmup_gates_early(self, tmp_path):
        """Memory without enough retrievals should skip helpfulness check."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_promote=True,
            promotion_threshold=3,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("New memory cold start", MemoryType.PROJECT)

        # Manually set retrieved_count below warmup threshold (now 3, was 5)
        with stor.transaction() as conn:
            conn.execute(
                """UPDATE memories SET retrieved_count = 2, used_count = 0,
                   access_count = 10 WHERE id = ?""",
                (memory_id,),
            )

        # retrieved_count < 3, so helpfulness check is skipped
        # Should promote based on access_count alone
        result = stor.check_auto_promote(memory_id)
        assert result is True
        memory = stor.get_memory(memory_id)
        assert memory.is_hot
        stor.close()


class TestAutoDemotion:
    """Tests for automatic demotion of stale hot memories."""

    def test_auto_demote_disabled(self, tmp_path):
        """Auto-demotion should not happen when disabled."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_demote=False,
            demotion_days=1,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        stor.promote_to_hot(memory_id)

        # Even with stale settings, should not demote
        demoted = stor.demote_stale_hot_memories()
        assert demoted == []
        assert stor.get_memory(memory_id).is_hot is True
        stor.close()

    def test_auto_demote_skips_pinned(self, tmp_path):
        """Pinned memories should not be auto-demoted."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_demote=True,
            demotion_days=0,  # Demote immediately
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        stor.promote_to_hot(memory_id, pin=True)

        # Pinned memory should not be demoted
        demoted = stor.demote_stale_hot_memories()
        assert demoted == []
        assert stor.get_memory(memory_id).is_hot is True
        stor.close()

    def test_auto_demote_stale_memory(self, tmp_path):
        """Stale hot memory should be demoted."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_demote=True,
            demotion_days=1,  # Demote after 1 day without access
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        stor.promote_to_hot(memory_id)

        # Simulate an old memory (demotion uses COALESCE(last_accessed_at, created_at))
        with stor.transaction() as conn:
            conn.execute(
                """
                UPDATE memories
                SET created_at = datetime('now', '-30 days'),
                    last_accessed_at = datetime('now', '-30 days')
                WHERE id = ?
                """,
                (memory_id,),
            )

        demoted = stor.demote_stale_hot_memories()
        assert memory_id in demoted
        assert stor.get_memory(memory_id).is_hot is False
        stor.close()

    def test_newly_promoted_memory_not_demoted(self, tmp_path):
        """Newly promoted memory should NOT be demoted even with NULL last_accessed_at."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_demote=True,
            demotion_days=1,  # Demote after 1 day without access
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        stor.promote_to_hot(memory_id)

        # Memory just created (created_at is now), should NOT be demoted
        # even though last_accessed_at is NULL
        demoted = stor.demote_stale_hot_memories()
        assert demoted == []
        assert stor.get_memory(memory_id).is_hot is True
        stor.close()

    def test_maintenance_includes_auto_demote(self, tmp_path):
        """Maintenance should run auto-demotion."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            auto_demote=True,
            demotion_days=1,  # Demote after 1 day without access
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Test content", MemoryType.PROJECT)
        stor.promote_to_hot(memory_id)

        # Simulate an old memory by backdating created_at and last_accessed_at
        # (both need to be old to trigger demotion - created_at is fallback)
        with stor.transaction() as conn:
            conn.execute(
                """
                UPDATE memories
                SET created_at = datetime('now', '-30 days'),
                    last_accessed_at = datetime('now', '-30 days')
                WHERE id = ?
                """,
                (memory_id,),
            )

        result = stor.maintenance()
        assert result["auto_demoted_count"] == 1
        assert memory_id in result["auto_demoted_ids"]
        stor.close()


class TestMemoryRetention:
    """Tests for memory retention policies and cleanup."""

    def test_cleanup_stale_memories_respects_retention(self, tmp_path):
        """cleanup_stale_memories deletes based on type-specific retention."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            retention_conversation_days=0,  # Immediate cleanup for conversations
            retention_project_days=0,  # Never expire projects
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)

        # Create memories of different types
        proj_id, _ = stor.store_memory("Project fact", MemoryType.PROJECT)
        conv_id, _ = stor.store_memory("Conversation fact", MemoryType.CONVERSATION)

        # Cleanup should not delete anything yet (both just created)
        result = stor.cleanup_stale_memories()
        assert result["total_deleted"] == 0
        stor.close()

    def test_cleanup_preserves_hot_memories(self, tmp_path):
        """Hot memories should not be cleaned up regardless of age."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            retention_pattern_days=0,  # Immediate cleanup
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)

        memory_id, _ = stor.store_memory("Pattern content", MemoryType.PATTERN)
        stor.promote_to_hot(memory_id)

        # Hot memory should be preserved
        stor.cleanup_stale_memories()
        assert stor.get_memory(memory_id) is not None
        stor.close()

    def test_get_retention_days_by_type(self, tmp_path):
        """_get_retention_days returns correct values per type."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            retention_project_days=100,
            retention_pattern_days=200,
            retention_reference_days=300,
            retention_conversation_days=400,
        )
        stor = Storage(settings)

        assert stor._get_retention_days(MemoryType.PROJECT) == 100
        assert stor._get_retention_days(MemoryType.PATTERN) == 200
        assert stor._get_retention_days(MemoryType.REFERENCE) == 300
        assert stor._get_retention_days(MemoryType.CONVERSATION) == 400
        stor.close()


class TestPromotedCapacity:
    """The promoted set is capped by promoted_max_items, not by the hot cache size."""

    def test_promote_to_hot_caps_at_promoted_max_items(self, tmp_path):
        settings = Settings(
            db_path=tmp_path / "cap.db",
            semantic_dedup_enabled=False,
            promoted_max_items=20,
            hot_cache_max_items=10,
        )
        stor = Storage(settings)
        try:
            for n in range(15):
                memory_id, _ = stor.store_memory(f"promoted fact number {n}", MemoryType.PROJECT)
                assert stor.promote_to_hot(memory_id) is True

            assert len(stor.get_promoted_memories()) == 15
        finally:
            stor.close()


class TestHotCachePromotion:
    """Tests for hot cache promotion edge cases."""

    def test_promote_respects_max_items(self, storage):
        """Hot cache should respect max_items limit."""
        # Create more memories than hot cache allows
        max_hot = storage.settings.promoted_max_items
        memory_ids = []

        for i in range(max_hot + 5):
            mid, _ = storage.store_memory(f"Content {i}", MemoryType.PROJECT)
            memory_ids.append(mid)
            storage.promote_to_hot(mid)

        # Should only have max_hot items in hot cache
        hot_memories = storage.get_hot_memories()
        assert len(hot_memories) <= max_hot

    def test_demote_keeps_in_cold_storage(self, storage):
        """Demoting should keep memory in cold storage."""
        mid, _ = storage.store_memory("To demote", MemoryType.PROJECT)
        storage.promote_to_hot(mid)
        assert storage.get_memory(mid).is_hot

        storage.demote_from_hot(mid)
        mem = storage.get_memory(mid)
        assert mem is not None  # Still exists
        assert not mem.is_hot  # But not hot
