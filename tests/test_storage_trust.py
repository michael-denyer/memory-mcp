"""Tests for memory trust."""

import tempfile
from pathlib import Path

from memory_mcp.config import Settings
from memory_mcp.storage import (
    TRUST_REASON_DEFAULTS,
    MemorySource,
    MemoryType,
    Storage,
    TrustReason,
)


class TestTrustReason:
    """Tests for contextual trust adjustments with reasons."""

    def test_adjust_trust_with_reason(self, storage):
        """adjust_trust() should record reason in history."""
        # Use mined memory (starts at 0.7) so we can increase trust
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT, source=MemorySource.MINED)
        original = storage.get_memory(mid)

        new_trust = storage.adjust_trust(mid, reason=TrustReason.USED_CORRECTLY)
        assert new_trust > original.trust_score

        # Check history was recorded
        history = storage.get_trust_history(mid)
        assert len(history) == 1
        assert history[0].reason == TrustReason.USED_CORRECTLY
        assert history[0].old_trust == original.trust_score
        assert abs(history[0].new_trust - new_trust) < 0.001

    def test_adjust_trust_uses_reason_default(self, storage):
        """adjust_trust() uses reason's default delta if not specified."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)
        original = storage.get_memory(mid)

        # EXPLICITLY_CONFIRMED has default boost of 0.15
        storage.adjust_trust(mid, reason=TrustReason.EXPLICITLY_CONFIRMED)
        updated = storage.get_memory(mid)

        expected_boost = TRUST_REASON_DEFAULTS[TrustReason.EXPLICITLY_CONFIRMED]
        # Manual memory starts at 1.0, so it caps at 1.0
        assert updated.trust_score == min(1.0, original.trust_score + expected_boost)

    def test_adjust_trust_custom_delta(self, storage):
        """adjust_trust() can override default delta."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT, source=MemorySource.MINED)
        original = storage.get_memory(mid)  # Mined starts at 0.7

        custom_boost = 0.25
        storage.adjust_trust(mid, reason=TrustReason.USED_CORRECTLY, delta=custom_boost)
        updated = storage.get_memory(mid)

        assert abs(updated.trust_score - (original.trust_score + custom_boost)) < 0.001

    def test_adjust_trust_with_note(self, storage):
        """adjust_trust() should store optional note."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)
        note_text = "Verified against current codebase"

        storage.adjust_trust(mid, reason=TrustReason.EXPLICITLY_CONFIRMED, note=note_text)

        history = storage.get_trust_history(mid)
        assert len(history) == 1
        assert history[0].note == note_text

    def test_weaken_trust_with_reason(self, storage):
        """weaken_trust() should support reason parameter."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)

        storage.weaken_trust(mid, reason=TrustReason.OUTDATED)

        history = storage.get_trust_history(mid)
        assert len(history) == 1
        assert history[0].reason == TrustReason.OUTDATED
        assert history[0].delta < 0  # Weakening should be negative


class TestConfidenceWeightedTrust:
    """Tests for confidence-weighted trust updates."""

    def test_similarity_scales_boost(self, storage):
        """High similarity should scale the trust boost."""
        # Create two memories
        mid1, _ = storage.store_memory("Memory one", MemoryType.PROJECT, source=MemorySource.MINED)
        mid2, _ = storage.store_memory("Memory two", MemoryType.PROJECT, source=MemorySource.MINED)

        # Adjust with different similarities
        storage.adjust_trust(mid1, reason=TrustReason.HIGH_SIMILARITY_HIT, similarity=0.95)
        storage.adjust_trust(mid2, reason=TrustReason.HIGH_SIMILARITY_HIT, similarity=0.70)

        history1 = storage.get_trust_history(mid1)
        history2 = storage.get_trust_history(mid2)

        # Higher similarity should result in larger boost
        assert history1[0].delta > history2[0].delta
        assert history1[0].similarity == 0.95
        assert history2[0].similarity == 0.70

    def test_similarity_recorded_in_history(self, storage):
        """Similarity should be recorded in trust history."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)

        storage.adjust_trust(mid, reason=TrustReason.HIGH_SIMILARITY_HIT, similarity=0.92)

        history = storage.get_trust_history(mid)
        assert len(history) == 1
        assert history[0].similarity == 0.92


class TestPerTypeTrustDecay:
    """Tests for per-memory-type trust decay rates."""

    def test_get_trust_decay_halflife(self, storage):
        """_get_trust_decay_halflife returns different values per type."""
        # Project memories should decay slowest (180 days default)
        project_halflife = storage._get_trust_decay_halflife(MemoryType.PROJECT)
        # Pattern memories decay faster (60 days default)
        pattern_halflife = storage._get_trust_decay_halflife(MemoryType.PATTERN)
        # Conversation memories decay fastest (30 days default)
        conversation_halflife = storage._get_trust_decay_halflife(MemoryType.CONVERSATION)

        assert project_halflife > pattern_halflife
        assert pattern_halflife > conversation_halflife

    def test_none_type_uses_default(self, storage):
        """None memory type should use default halflife."""
        default_halflife = storage._get_trust_decay_halflife(None)
        assert default_halflife == storage.settings.trust_decay_halflife_days


class TestTrustHistory:
    """Tests for trust history audit trail."""

    def test_get_trust_history_empty(self, storage):
        """get_trust_history returns empty list for new memory."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)

        history = storage.get_trust_history(mid)
        assert history == []

    def test_get_trust_history_multiple_events(self, storage):
        """get_trust_history returns all events in order."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT, source=MemorySource.MINED)

        # Make several adjustments
        storage.adjust_trust(mid, reason=TrustReason.USED_CORRECTLY)
        storage.adjust_trust(mid, reason=TrustReason.EXPLICITLY_CONFIRMED)
        storage.adjust_trust(mid, reason=TrustReason.OUTDATED)

        history = storage.get_trust_history(mid)
        assert len(history) == 3

        # Should be ordered by most recent first (using id DESC)
        assert history[0].reason == TrustReason.OUTDATED
        assert history[1].reason == TrustReason.EXPLICITLY_CONFIRMED
        assert history[2].reason == TrustReason.USED_CORRECTLY

    def test_get_trust_history_limit(self, storage):
        """get_trust_history respects limit parameter."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT, source=MemorySource.MINED)

        # Make 5 adjustments
        for _ in range(5):
            storage.adjust_trust(mid, reason=TrustReason.USED_CORRECTLY)

        history = storage.get_trust_history(mid, limit=3)
        assert len(history) == 3

    def test_trust_history_table_created(self, storage):
        """trust_history table should exist in schema."""
        with storage._connection() as conn:
            result = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='trust_history'"
            ).fetchone()
            assert result is not None


class TestAutoTrustBoostOnRecall:
    """Tests for automatic trust boost on high-similarity recall."""

    def test_high_similarity_recall_boosts_trust(self, tmp_path):
        """Recall with high similarity should auto-boost trust."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            trust_auto_strengthen_on_recall=True,
            trust_high_similarity_threshold=0.80,  # Lower threshold for test
        )
        stor = Storage(settings)

        # Create memory that should match well
        mid, _ = stor.store_memory(
            "PostgreSQL database configuration",
            MemoryType.PROJECT,
            source=MemorySource.MINED,
        )

        # Recall with very similar query - should trigger auto-boost
        result = stor.recall("PostgreSQL database settings", threshold=0.5)

        # If similarity is high enough, trust should have increased
        if result.memories and result.memories[0].similarity >= 0.80:
            history = stor.get_trust_history(mid)
            # Should have a HIGH_SIMILARITY_HIT event
            high_sim_events = [h for h in history if h.reason == TrustReason.HIGH_SIMILARITY_HIT]
            assert len(high_sim_events) >= 1

        stor.close()

    def test_auto_trust_boost_disabled(self, tmp_path):
        """Auto-trust boost should respect config setting."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            trust_auto_strengthen_on_recall=False,
        )
        stor = Storage(settings)

        mid, _ = stor.store_memory("PostgreSQL database configuration", MemoryType.PROJECT)

        # Recall shouldn't boost trust when disabled
        stor.recall("PostgreSQL database", threshold=0.5)

        history = stor.get_trust_history(mid)
        assert len(history) == 0  # No trust changes

        stor.close()


class TestImportanceScoring:
    """Tests for importance scoring at admission."""

    def test_compute_importance_score_short_content(self):
        """Short content gets low importance score."""
        from memory_mcp.helpers import compute_importance_score

        score = compute_importance_score("Hi")
        assert score < 0.5

    def test_compute_importance_score_code_content(self):
        """Code content gets higher importance score than short plain text."""
        from memory_mcp.helpers import compute_importance_score

        code = "def hello_world():\n    print('Hello')"
        plain = "Hello world"
        code_score = compute_importance_score(code)
        plain_score = compute_importance_score(plain)
        # Code content should score higher than plain short text
        assert code_score > plain_score

    def test_compute_importance_score_with_entities(self):
        """Content with entities gets higher score."""
        from memory_mcp.helpers import compute_importance_score

        content = "Deploy to https://api.example.com using version 1.2.3"
        score = compute_importance_score(content)
        assert score > 0.3

    def test_get_importance_breakdown(self):
        """get_importance_breakdown returns component details."""
        from memory_mcp.helpers import get_importance_breakdown

        content = "```python\nimport os\n```"
        breakdown = get_importance_breakdown(content)

        assert "score" in breakdown
        assert "length" in breakdown
        assert "code" in breakdown
        assert "entities" in breakdown

    def test_importance_score_stored_with_memory(self, tmp_path):
        """Importance score is stored when memory is created."""
        settings = Settings(
            db_path=tmp_path / "importance.db",
            importance_scoring_enabled=True,
        )
        stor = Storage(settings)

        mid, _ = stor.store_memory(
            content="def calculate_total(items):\n    return sum(items)",
            memory_type=MemoryType.PATTERN,
        )

        mem = stor.get_memory(mid)
        # Should have a computed importance score (not 0)
        assert mem.importance_score > 0
        # Code content should score higher than very short plain text
        assert mem.importance_score > 0.1

        stor.close()


class TestTrustScoring:
    """Tests for MemoryMCP-8fx: Trust scores and provenance tracking."""

    def test_manual_memory_has_high_trust(self, storage):
        """Manual memories should have trust_score=1.0 by default."""
        mid, _ = storage.store_memory(
            "Manual content", MemoryType.PROJECT, source=MemorySource.MANUAL
        )
        mem = storage.get_memory(mid)
        assert mem.trust_score == storage.settings.trust_score_manual
        assert mem.trust_score == 1.0

    def test_mined_memory_has_lower_trust(self, storage):
        """Mined memories should have lower trust score."""
        mid, _ = storage.store_memory(
            "Mined content", MemoryType.PATTERN, source=MemorySource.MINED
        )
        mem = storage.get_memory(mid)
        assert mem.trust_score == storage.settings.trust_score_mined
        assert mem.trust_score == 0.7

    def test_manual_memory_no_extraction_timestamp(self, storage):
        """Manual memories should not have extracted_at set."""
        mid, _ = storage.store_memory(
            "Manual entry", MemoryType.PROJECT, source=MemorySource.MANUAL
        )
        mem = storage.get_memory(mid)
        assert mem.extracted_at is None
        assert mem.source_log_id is None

    def test_trust_score_decayed_computed_in_recall(self, storage):
        """Recall should compute decayed trust score."""
        storage.store_memory("Trust decay test", MemoryType.PROJECT)

        result = storage.recall("trust decay", threshold=0.3)
        assert len(result.memories) > 0

        mem = result.memories[0]
        assert mem.trust_score_decayed is not None
        # For fresh memory, decayed should be close to base trust
        assert mem.trust_score_decayed > 0.99

    def test_trust_weight_affects_ranking(self):
        """When trust weight is non-zero, it should affect ranking."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                db_path=Path(tmpdir) / "trust.db",
                recall_similarity_weight=0.5,
                recall_recency_weight=0.2,
                recall_access_weight=0.1,
                recall_trust_weight=0.2,  # Enable trust in ranking
            )
            storage = Storage(settings)

            # Store manual (trust=1.0) and mined (trust=0.7) memories
            id_manual, _ = storage.store_memory(
                "Manual database info", MemoryType.PROJECT, source=MemorySource.MANUAL
            )
            id_mined, _ = storage.store_memory(
                "Mined database info", MemoryType.PATTERN, source=MemorySource.MINED
            )

            result = storage.recall("database info", threshold=0.3)
            assert len(result.memories) == 2

            # Manual should rank higher due to trust
            # (assuming similar similarity and recency)
            mem1, mem2 = result.memories
            assert mem1.trust_score > mem2.trust_score

            storage.close()

    def test_custom_trust_scores_in_config(self):
        """Custom trust scores should be configurable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                db_path=Path(tmpdir) / "custom_trust.db",
                trust_score_manual=0.9,
                trust_score_mined=0.5,
            )
            storage = Storage(settings)

            mid_manual, _ = storage.store_memory(
                "Custom manual", MemoryType.PROJECT, source=MemorySource.MANUAL
            )
            mid_mined, _ = storage.store_memory(
                "Custom mined", MemoryType.PATTERN, source=MemorySource.MINED
            )

            assert storage.get_memory(mid_manual).trust_score == 0.9
            assert storage.get_memory(mid_mined).trust_score == 0.5

            storage.close()

    def test_schema_migration_v3_adds_trust_columns(self):
        """Migration to v3 should add trust_score and provenance columns."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(db_path=Path(tmpdir) / "migrate.db")
            storage = Storage(settings)

            # Check schema version is at least 3
            assert storage.get_schema_version() >= 3

            # Check columns exist
            conn = storage._get_connection()
            columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}

            assert "trust_score" in columns
            assert "source_log_id" in columns
            assert "extracted_at" in columns

            storage.close()


class TestTrustStrengthening:
    """Tests for trust strengthening/weakening system (Engram-inspired)."""

    def test_weaken_trust_decreases_score(self, storage):
        """weaken_trust() should decrease the trust score."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)
        original = storage.get_memory(mid)
        original_trust = original.trust_score  # 1.0 for manual

        new_trust = storage.weaken_trust(mid, penalty=0.2)
        assert abs(new_trust - (original_trust - 0.2)) < 0.001

        # Verify persisted
        updated = storage.get_memory(mid)
        assert abs(updated.trust_score - new_trust) < 0.001

    def test_weaken_trust_floors_at_zero(self, storage):
        """weaken_trust() should floor trust at 0.0."""
        # Use mined memory which starts at 0.7
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT, source=MemorySource.MINED)

        # Weaken with a large penalty to definitely hit zero
        storage.weaken_trust(mid, penalty=1.0)

        updated = storage.get_memory(mid)
        assert updated.trust_score == 0.0

    def test_weaken_trust_nonexistent_returns_none(self, storage):
        """weaken_trust() should return None for nonexistent memory."""
        result = storage.weaken_trust(99999, penalty=0.1)
        assert result is None

    def test_trust_decay_uses_last_accessed(self, storage):
        """Trust decay should use last_accessed_at when available."""
        mid, _ = storage.store_memory("Test memory", MemoryType.PROJECT)

        # Adjust with a zero delta to refresh last_accessed_at
        storage.adjust_trust(mid, reason=TrustReason.USED_CORRECTLY, delta=0.0)

        # The memory should have minimal decay since it was just accessed
        result = storage.recall("Test memory", threshold=0.0)
        assert len(result.memories) == 1

        mem = result.memories[0]
        # Trust should be close to base since recently accessed
        assert mem.trust_score_decayed is not None
        assert mem.trust_score_decayed > 0.9  # Minimal decay
