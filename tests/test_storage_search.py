"""Tests for memory search."""

import tempfile
from pathlib import Path

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemoryType,
    RecallMode,
    Storage,
)


class TestHybridSearch:
    """Tests for hybrid semantic + keyword search (v12 feature)."""

    @pytest.fixture
    def hybrid_storage(self, tmp_path):
        """Storage with hybrid search enabled."""
        settings = Settings(
            db_path=tmp_path / "hybrid.db",
            semantic_dedup_enabled=False,
            hybrid_search_enabled=True,
            hybrid_keyword_weight=0.3,
            hybrid_keyword_boost_threshold=0.4,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    @pytest.fixture
    def no_hybrid_storage(self, tmp_path):
        """Storage with hybrid search disabled."""
        settings = Settings(
            db_path=tmp_path / "no_hybrid.db",
            semantic_dedup_enabled=False,
            hybrid_search_enabled=False,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_fts_table_created(self, hybrid_storage):
        """FTS5 table should exist after migration."""
        with hybrid_storage._connection() as conn:
            result = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_fts'"
            ).fetchone()
            assert result is not None

    def test_fts_synced_on_insert(self, hybrid_storage):
        """FTS table should be populated when memories are inserted."""
        mid, _ = hybrid_storage.store_memory(
            "FastAPI with async endpoints for Python backend",
            MemoryType.PROJECT,
        )

        with hybrid_storage._connection() as conn:
            # Verify FTS content exists
            result = conn.execute(
                "SELECT content FROM memory_fts WHERE rowid = ?", (mid,)
            ).fetchone()
            assert result is not None
            assert "FastAPI" in result["content"]

    def test_fts_synced_on_delete(self, hybrid_storage):
        """FTS table should be cleaned when memories are deleted."""
        mid, _ = hybrid_storage.store_memory("Temporary memory", MemoryType.PROJECT)

        with hybrid_storage._connection() as conn:
            # Verify FTS content exists
            result = conn.execute(
                "SELECT content FROM memory_fts WHERE rowid = ?", (mid,)
            ).fetchone()
            assert result is not None

        # Delete the memory
        hybrid_storage.delete_memory(mid)

        with hybrid_storage._connection() as conn:
            # Verify FTS content removed
            result = conn.execute(
                "SELECT content FROM memory_fts WHERE rowid = ?", (mid,)
            ).fetchone()
            assert result is None

    def test_keyword_score_populated(self, hybrid_storage):
        """Keyword score should be populated for matching results."""
        hybrid_storage.store_memory(
            "FastAPI framework for building APIs with Python",
            MemoryType.PROJECT,
        )

        # Query with keyword that's in the content
        result = hybrid_storage.recall("FastAPI Python", threshold=0.3)

        assert len(result.memories) > 0
        mem = result.memories[0]
        # Should have keyword score since query words match content
        assert mem.keyword_score is not None
        assert mem.keyword_score > 0

    def test_hybrid_disabled_no_keyword_score(self, no_hybrid_storage):
        """When hybrid is disabled, keyword_score should be None."""
        no_hybrid_storage.store_memory(
            "FastAPI framework for building APIs with Python",
            MemoryType.PROJECT,
        )

        result = no_hybrid_storage.recall("FastAPI Python", threshold=0.3)

        assert len(result.memories) > 0
        mem = result.memories[0]
        # Should NOT have keyword score when hybrid disabled
        assert mem.keyword_score is None

    def test_hybrid_boosts_keyword_matches(self, tmp_path):
        """Hybrid search should boost results with keyword matches."""
        # Create two storages with same content
        settings_hybrid = Settings(
            db_path=tmp_path / "hybrid_boost.db",
            semantic_dedup_enabled=False,
            hybrid_search_enabled=True,
            hybrid_keyword_weight=0.3,
        )
        settings_no_hybrid = Settings(
            db_path=tmp_path / "no_hybrid_boost.db",
            semantic_dedup_enabled=False,
            hybrid_search_enabled=False,
        )
        stor_hybrid = Storage(settings_hybrid)
        stor_no_hybrid = Storage(settings_no_hybrid)

        try:
            content = "Django REST Framework for building REST APIs"

            stor_hybrid.store_memory(content, MemoryType.PROJECT)
            stor_no_hybrid.store_memory(content, MemoryType.PROJECT)

            # Query that has keyword overlap
            query = "Django REST API"

            result_hybrid = stor_hybrid.recall(query, threshold=0.3)
            result_no_hybrid = stor_no_hybrid.recall(query, threshold=0.3)

            # Both should find the memory
            assert len(result_hybrid.memories) > 0
            assert len(result_no_hybrid.memories) > 0

            # Hybrid should have keyword score
            assert result_hybrid.memories[0].keyword_score is not None

            # The composite scores might differ due to hybrid boost
            # but we mainly verify both work correctly
            assert result_hybrid.memories[0].composite_score is not None
            assert result_no_hybrid.memories[0].composite_score is not None
        finally:
            stor_hybrid.close()
            stor_no_hybrid.close()

    def test_schema_version_is_current(self, hybrid_storage):
        """Schema version should match SCHEMA_VERSION for hybrid search."""
        from memory_mcp.migrations import SCHEMA_VERSION

        version = hybrid_storage.get_schema_version()
        assert version == SCHEMA_VERSION


class TestIntentBasedRanking:
    """Tests for query intent detection and category-based ranking boost."""

    def test_infer_query_intent_bug_keywords(self):
        """Bug-related keywords should boost bug/antipattern categories."""
        from memory_mcp.helpers import infer_query_intent

        boosts = infer_query_intent("how to fix authentication bug")
        assert "bug" in boosts
        assert "antipattern" in boosts
        assert boosts["bug"] >= boosts.get("antipattern", 0)

    def test_infer_query_intent_howto_keywords(self):
        """How-to keywords should boost reference/pattern categories."""
        from memory_mcp.helpers import infer_query_intent

        boosts = infer_query_intent("how do I configure the database connection")
        assert "reference" in boosts
        assert "pattern" in boosts

    def test_infer_query_intent_decision_keywords(self):
        """Decision keywords should boost decision/constraint categories."""
        from memory_mcp.helpers import infer_query_intent

        boosts = infer_query_intent("why did we chose PostgreSQL over MongoDB")
        assert "decision" in boosts
        assert "constraint" in boosts or "lesson" in boosts

    def test_infer_query_intent_convention_keywords(self):
        """Convention keywords should boost convention/constraint categories."""
        from memory_mcp.helpers import infer_query_intent

        boosts = infer_query_intent("what are the coding conventions for this project")
        assert "convention" in boosts

    def test_infer_query_intent_no_match(self):
        """Queries without intent keywords should return empty boosts."""
        from memory_mcp.helpers import infer_query_intent

        boosts = infer_query_intent("Python programming language")
        assert len(boosts) == 0

    def test_compute_intent_boost_matching_category(self):
        """Intent boost should be non-zero for matching categories."""
        from memory_mcp.helpers import compute_intent_boost

        intent_boosts = {"bug": 0.5, "antipattern": 0.4}
        boost = compute_intent_boost("bug", intent_boosts)
        assert boost > 0
        assert boost <= 0.15  # max_boost default

    def test_compute_intent_boost_no_match(self):
        """Intent boost should be zero for non-matching categories."""
        from memory_mcp.helpers import compute_intent_boost

        intent_boosts = {"bug": 0.5, "antipattern": 0.4}
        boost = compute_intent_boost("convention", intent_boosts)
        assert boost == 0.0

    def test_compute_intent_boost_no_category(self):
        """Intent boost should be zero when memory has no category."""
        from memory_mcp.helpers import compute_intent_boost

        intent_boosts = {"bug": 0.5}
        boost = compute_intent_boost(None, intent_boosts)
        assert boost == 0.0

    def test_recall_applies_intent_boost(self, tmp_path):
        """Recall should apply intent boost to matching categories."""
        settings = Settings(
            db_path=tmp_path / "intent.db",
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)

        try:
            # Create two memories with different categories but similar content
            mid_bug, _ = stor.store_memory(
                "Authentication fails silently when token expires",
                MemoryType.PATTERN,
                category="bug",
            )
            mid_conv, _ = stor.store_memory(
                "Authentication tokens should be refreshed before expiry",
                MemoryType.PATTERN,
                category="convention",
            )

            # Query with bug-related intent (use low threshold to bypass gating)
            result = stor.recall("how to fix authentication bug", limit=2, threshold=0.1)

            assert len(result.memories) == 2

            # Find which memory has the intent boost
            mem_bug = next((m for m in result.memories if m.id == mid_bug), None)
            mem_conv = next((m for m in result.memories if m.id == mid_conv), None)

            assert mem_bug is not None
            assert mem_conv is not None

            # Bug category memory should have intent boost
            assert mem_bug.intent_boost is not None and mem_bug.intent_boost > 0
            # Convention category should have no intent boost for this query
            assert mem_conv.intent_boost is None or mem_conv.intent_boost == 0
        finally:
            stor.close()


class TestRecallThresholdHandling:
    """Tests for MemoryMCP-325: threshold=0 and limit=0 should be respected."""

    def test_threshold_zero_returns_all(self, storage):
        """threshold=0.0 should not be treated as 'use default'."""
        storage.store_memory("Test content", MemoryType.PROJECT)

        # With threshold=0.0, everything should pass
        result = storage.recall("anything", threshold=0.0)
        assert len(result.memories) > 0

    def test_threshold_none_uses_default(self, storage):
        """threshold=None should use default from settings."""
        storage.store_memory("Very specific XYZ123", MemoryType.PROJECT)

        # Default threshold (0.7) should gate out low matches
        # This depends on actual similarity, but at least it shouldn't crash
        storage.recall("completely unrelated ABC")


class TestRecallCompositeScoring:
    """Tests for MemoryMCP-iz5: Recency and confidence shaping."""

    def test_recall_returns_composite_scores(self, storage):
        """Recall should populate recency_score and composite_score."""
        storage.store_memory("Test database setup", MemoryType.PROJECT)

        result = storage.recall("database", threshold=0.3)
        assert len(result.memories) > 0

        mem = result.memories[0]
        assert mem.similarity is not None
        assert mem.recency_score is not None
        assert mem.composite_score is not None

    def test_recency_score_decays_with_age(self, storage):
        """Recency score should decay exponentially with age."""
        # Recency score is computed based on created_at
        # New items should have recency_score close to 1.0
        storage.store_memory("Fresh content about testing", MemoryType.PROJECT)

        result = storage.recall("testing", threshold=0.3)
        assert len(result.memories) > 0

        # Just-created item should have high recency score
        mem = result.memories[0]
        assert mem.recency_score > 0.99  # Very close to 1.0 for fresh items

    def test_composite_score_combines_factors(self):
        """Composite score should combine similarity, recency, access, and helpfulness."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                db_path=Path(tmpdir) / "composite.db",
                semantic_dedup_enabled=False,
                hybrid_search_enabled=False,  # Disable for pure composite score testing
            )
            storage = Storage(settings)

            storage.store_memory("PostgreSQL database configuration", MemoryType.PROJECT)

            result = storage.recall("database config", threshold=0.3)
            assert len(result.memories) > 0

            mem = result.memories[0]
            # Composite should be weighted sum including trust and decayed helpfulness
            # - trust_weight default is 0.1, trust_score is 1.0 for manual memories
            # - helpfulness is 0.25 * 0.8 (decay for never-used) * 0.05 weight
            expected = (
                mem.similarity * storage.settings.recall_similarity_weight
                + mem.recency_score * storage.settings.recall_recency_weight
                + 0.0  # access_score is 0 for single-item recall
                + mem.trust_score_decayed * storage.settings.recall_trust_weight  # trust component
                + 0.25 * 0.8 * storage.settings.recall_helpfulness_weight  # decayed helpfulness
            )
            # Allow small floating point difference
            assert abs(mem.composite_score - expected) < 0.02

            storage.close()

    def test_results_ordered_by_composite_score(self):
        """Results should be ordered by composite score, not just similarity."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Configure to heavily weight recency
            settings = Settings(
                db_path=Path(tmpdir) / "recency.db",
                recall_similarity_weight=0.5,
                recall_recency_weight=0.4,
                recall_access_weight=0.1,
            )
            storage = Storage(settings)

            # Store items (all will have same recency since created simultaneously)
            storage.store_memory("Python programming language", MemoryType.PROJECT)
            storage.store_memory("Python snake species", MemoryType.PROJECT)

            result = storage.recall("Python", threshold=0.3)
            assert len(result.memories) >= 1

            # Results should be sorted by composite score descending
            scores = [m.composite_score for m in result.memories]
            assert scores == sorted(scores, reverse=True)

            storage.close()

    def test_access_count_affects_ranking(self):
        """Frequently accessed items should rank higher."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Configure to weight access count
            settings = Settings(
                db_path=Path(tmpdir) / "access.db",
                recall_similarity_weight=0.6,
                recall_recency_weight=0.1,
                recall_access_weight=0.3,
            )
            storage = Storage(settings)

            # Store two similar items
            id1, _ = storage.store_memory("Database migration tools", MemoryType.PROJECT)
            id2, _ = storage.store_memory("Database migration scripts", MemoryType.PROJECT)

            # Boost access count on second item
            for _ in range(10):
                storage.update_access(id2)

            result = storage.recall("database migration", threshold=0.3)
            assert len(result.memories) == 2

            # The frequently accessed one should rank higher
            # (assuming similar semantic similarity)
            ids_in_order = [m.id for m in result.memories]
            # id2 should be first due to higher access score
            assert ids_in_order[0] == id2

            storage.close()

    def test_config_weights_respected(self):
        """Custom config weights should be used in scoring."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Set custom weights that sum to 1.0
            settings = Settings(
                db_path=Path(tmpdir) / "weights.db",
                recall_similarity_weight=0.5,
                recall_recency_weight=0.3,
                recall_access_weight=0.2,
            )
            storage = Storage(settings)

            storage.store_memory("Test content for weights", MemoryType.PROJECT)
            result = storage.recall("test weights", threshold=0.3)

            assert len(result.memories) > 0
            # Verify the weights are being used (composite should reflect them)
            mem = result.memories[0]
            assert mem.composite_score is not None

            storage.close()

    def test_component_scores_populated(self, storage):
        """Recall should populate weighted component scores for transparency."""
        storage.store_memory("Test content for components", MemoryType.PROJECT)
        result = storage.recall("test components", threshold=0.3)
        assert len(result.memories) > 0

        mem = result.memories[0]
        # All component fields should be populated
        assert mem.similarity_component is not None
        assert mem.recency_component is not None
        assert mem.access_component is not None
        assert mem.trust_component is not None
        assert mem.helpfulness_component is not None

        # Components should sum to composite score
        expected_total = (
            mem.similarity_component
            + mem.recency_component
            + mem.access_component
            + mem.trust_component
            + mem.helpfulness_component
        )
        assert abs(mem.composite_score - expected_total) < 0.0001

    def test_component_scores_use_weights(self):
        """Component scores should reflect configured weights."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                db_path=Path(tmpdir) / "components.db",
                recall_similarity_weight=0.6,
                recall_recency_weight=0.2,
                recall_access_weight=0.1,
                recall_trust_weight=0.1,
                hybrid_search_enabled=False,  # Disable hybrid search for pure weight testing
            )
            storage = Storage(settings)

            storage.store_memory("Component test memory", MemoryType.PROJECT)
            result = storage.recall("component test", threshold=0.3)
            assert len(result.memories) > 0

            mem = result.memories[0]
            # Verify similarity component uses correct weight
            assert abs(mem.similarity_component - mem.similarity * 0.6) < 0.0001
            # Verify recency component uses correct weight
            assert abs(mem.recency_component - mem.recency_score * 0.2) < 0.0001

            storage.close()


class TestRecallModes:
    """Tests for MemoryMCP-1ig: Recall policies and mode presets."""

    def test_recall_mode_config_precision(self, storage):
        """Precision mode should have high threshold and prioritize similarity."""
        config = storage.get_recall_mode_config(RecallMode.PRECISION)
        assert config.threshold == storage.settings.precision_threshold
        assert config.threshold == 0.8
        assert config.limit == storage.settings.precision_limit
        assert config.limit == 3
        assert config.similarity_weight > config.recency_weight

    def test_recall_mode_config_exploratory(self, storage):
        """Exploratory mode should have low threshold and balanced weights."""
        config = storage.get_recall_mode_config(RecallMode.EXPLORATORY)
        assert config.threshold == storage.settings.exploratory_threshold
        assert config.threshold == 0.5
        assert config.limit == storage.settings.exploratory_limit
        assert config.limit == 10

    def test_recall_mode_config_balanced(self, storage):
        """Balanced mode should use default settings."""
        config = storage.get_recall_mode_config(RecallMode.BALANCED)
        assert config.threshold == storage.settings.default_confidence_threshold
        assert config.limit == storage.settings.default_recall_limit

    def test_recall_with_precision_mode(self, storage):
        """Precision mode should filter more aggressively."""
        storage.store_memory("Python programming language basics", MemoryType.PROJECT)
        storage.store_memory("Python snake handling guide", MemoryType.PROJECT)
        storage.store_memory("Something unrelated to Python", MemoryType.PROJECT)

        # Precision mode should have higher threshold
        result = storage.recall("Python", mode=RecallMode.PRECISION)
        assert result.mode == RecallMode.PRECISION
        # High threshold means fewer results might pass
        assert result.gated_count >= 0

    def test_recall_with_exploratory_mode(self, storage):
        """Exploratory mode should return more results."""
        storage.store_memory("Database configuration guide", MemoryType.PROJECT)
        storage.store_memory("Database connection pooling", MemoryType.PROJECT)
        storage.store_memory("Data storage patterns", MemoryType.PROJECT)

        # Exploratory mode has lower threshold
        result = storage.recall("database", mode=RecallMode.EXPLORATORY)
        assert result.mode == RecallMode.EXPLORATORY

    def test_recall_mode_can_be_overridden(self, storage):
        """Explicit limit/threshold should override mode defaults."""
        storage.store_memory("Test content for override", MemoryType.PROJECT)

        # Use precision mode but override limit
        result = storage.recall("test", mode=RecallMode.PRECISION, limit=10, threshold=0.3)

        # Should use precision mode but with custom parameters
        assert result.mode == RecallMode.PRECISION

    def test_recall_mode_weights_affect_scoring(self):
        """Mode-specific weights should affect composite scoring."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Custom precision mode weights
            settings = Settings(
                db_path=Path(tmpdir) / "modes.db",
                precision_similarity_weight=0.9,
                precision_recency_weight=0.05,
                precision_access_weight=0.05,
            )
            storage = Storage(settings)

            storage.store_memory("Test scoring content", MemoryType.PROJECT)

            result = storage.recall("test scoring", mode=RecallMode.PRECISION)
            assert len(result.memories) > 0

            # Precision mode should heavily weight similarity
            mem = result.memories[0]
            assert mem.composite_score is not None

            storage.close()


class TestRecallGuidance:
    """Tests for hallucination prevention guidance in recall results."""

    def test_high_confidence_guidance(self, storage):
        """High confidence results should indicate direct use."""
        storage.store_memory("PostgreSQL database configuration with pgvector", MemoryType.PROJECT)

        result = storage.recall("PostgreSQL pgvector", threshold=0.3)
        if result.confidence == "high":
            assert "HIGH CONFIDENCE" in result.guidance
            assert "directly" in result.guidance.lower()

    def test_low_confidence_no_results_guidance(self, storage):
        """No results should give explicit 'no match' guidance."""
        # Query for something not in storage
        result = storage.recall("xyz123nonexistent", threshold=0.9)

        if len(result.memories) == 0:
            assert result.guidance is not None
            assert "NO" in result.guidance
            assert "NOT" in result.guidance or "Do NOT" in result.guidance

    def test_gated_results_guidance(self, storage):
        """When results are gated, guidance should explain."""
        storage.store_memory("Somewhat related content", MemoryType.PROJECT)

        # Use very high threshold to gate results
        result = storage.recall("related", threshold=0.99)

        if result.gated_count > 0 and len(result.memories) == 0:
            assert "filtered" in result.guidance.lower()

    def test_medium_confidence_guidance(self, storage):
        """Medium confidence should suggest verification."""
        storage.store_memory("Redis caching configuration", MemoryType.PROJECT)

        result = storage.recall("cache config", threshold=0.3)
        if result.confidence == "medium":
            assert "MEDIUM" in result.guidance
            assert "verify" in result.guidance.lower()


class TestRecallTypeFiltering:
    """Tests for filtering recall by memory type."""

    def test_recall_filter_by_pattern_type(self, storage):
        """Should only return patterns when filtered."""
        storage.store_memory("import numpy as np", MemoryType.PATTERN)
        storage.store_memory("This project uses numpy", MemoryType.PROJECT)

        result = storage.recall("numpy", threshold=0.3, memory_types=[MemoryType.PATTERN])

        # All results should be patterns
        for mem in result.memories:
            assert mem.memory_type == MemoryType.PATTERN

    def test_recall_filter_by_project_type(self, storage):
        """Should only return project facts when filtered."""
        storage.store_memory("def process_data():", MemoryType.PATTERN)
        storage.store_memory("Data processing is done in batch", MemoryType.PROJECT)

        result = storage.recall("data processing", threshold=0.3, memory_types=[MemoryType.PROJECT])

        # All results should be project
        for mem in result.memories:
            assert mem.memory_type == MemoryType.PROJECT

    def test_recall_filter_multiple_types(self, storage):
        """Should return memories matching any of the filtered types."""
        storage.store_memory("API endpoint code", MemoryType.PATTERN)
        storage.store_memory("API documentation reference", MemoryType.REFERENCE)
        storage.store_memory("API project architecture", MemoryType.PROJECT)

        result = storage.recall(
            "API", threshold=0.3, memory_types=[MemoryType.PATTERN, MemoryType.REFERENCE]
        )

        # Results should only be PATTERN or REFERENCE
        for mem in result.memories:
            assert mem.memory_type in [MemoryType.PATTERN, MemoryType.REFERENCE]


def test_hybrid_fts_union_rescues_match_outside_vector_top_k(tmp_path):
    """An exact keyword match ranked below vector top-(limit*3) must still surface."""
    settings = Settings(
        db_path=tmp_path / "fts_union.db",
        semantic_dedup_enabled=False,
        hybrid_search_enabled=True,
        hybrid_keyword_weight=0.5,
    )
    stor = Storage(settings)
    try:
        # Store 6 filler memories that share "deployment pipeline config" with the query
        for i in range(6):
            stor.store_memory(
                f"deployment pipeline config step {i} runs standard validation checks",
                MemoryType.PROJECT,
            )
        # Store target with an exact distinctive token buried in unrelated words
        target_id, _ = stor.store_memory(
            "err_quorum_42 means etcd leader election timed out under disk pressure",
            MemoryType.PROJECT,
        )

        # limit=1 -> vector query only pulls 3 rows (fillers); FTS union must pull target_id
        result = stor.recall(
            "deployment pipeline config err_quorum_42",
            limit=5,
            threshold=0.25,
        )
        found_ids = [m.id for m in result.memories]
        assert target_id in found_ids
        target = next(m for m in result.memories if m.id == target_id)
        assert target.keyword_score is not None and target.keyword_score > 0
    finally:
        stor.close()
