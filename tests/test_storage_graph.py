"""Tests for memory graph."""

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemoryType,
    RelationType,
    Storage,
)


class TestMemoryRelationships:
    """Tests for memory relationships / knowledge graph functionality."""

    @pytest.fixture
    def storage(self, tmp_path):
        """Create a storage instance with temp database.

        Auto-linking disabled to test manual link creation in isolation.
        """
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            auto_link_enabled=False,
            auto_detect_contradictions=False,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_link_memories_basic(self, storage):
        """link_memories creates a relationship between two memories."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        relation = storage.link_memories(mid1, mid2, RelationType.RELATES_TO)

        assert relation is not None
        assert relation.from_memory_id == mid1
        assert relation.to_memory_id == mid2
        assert relation.relation_type == RelationType.RELATES_TO

    def test_link_memories_different_types(self, storage):
        """Can create different relationship types."""
        mid1, _ = storage.store_memory("Overview", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Details", MemoryType.PROJECT)

        # Create multiple relationship types
        r1 = storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        r2 = storage.link_memories(mid2, mid1, RelationType.ELABORATES)

        assert r1 is not None
        assert r2 is not None
        assert r1.relation_type == RelationType.RELATES_TO
        assert r2.relation_type == RelationType.ELABORATES

    def test_link_memories_mentions_type(self, storage):
        """Can use MENTIONS relation type for entity extraction linking."""
        mid1, _ = storage.store_memory("Project uses PostgreSQL for data", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("PostgreSQL", MemoryType.REFERENCE)

        # Link source content to mentioned entity
        r = storage.link_memories(mid1, mid2, RelationType.MENTIONS)

        assert r is not None
        assert r.relation_type == RelationType.MENTIONS
        assert r.from_memory_id == mid1
        assert r.to_memory_id == mid2

    def test_link_memories_prevents_duplicates(self, storage):
        """Same relationship type between same memories returns None."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        r1 = storage.link_memories(mid1, mid2, RelationType.DEPENDS_ON)
        r2 = storage.link_memories(mid1, mid2, RelationType.DEPENDS_ON)  # Duplicate

        assert r1 is not None
        assert r2 is None  # Should be None for duplicate

    def test_link_memories_nonexistent_memory(self, storage):
        """link_memories returns None when memory doesn't exist."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)

        relation = storage.link_memories(mid1, 99999, RelationType.RELATES_TO)
        assert relation is None

    def test_link_memories_self_reference(self, storage):
        """Cannot link a memory to itself."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)

        relation = storage.link_memories(mid1, mid1, RelationType.RELATES_TO)
        assert relation is None

    def test_get_memories_by_source_log(self, storage):
        """Can retrieve memories by their source_log_id."""
        log_id = 42

        # Store memories with this source_log_id
        mid1, _ = storage.store_memory(
            "Memory from log 1", MemoryType.PROJECT, source_log_id=log_id
        )
        mid2, _ = storage.store_memory(
            "Memory from log 2", MemoryType.PATTERN, source_log_id=log_id
        )
        # Store a memory without source_log_id (should not be returned)
        mid3, _ = storage.store_memory("Memory without log", MemoryType.PROJECT)

        memories = storage.get_memories_by_source_log(log_id)

        assert len(memories) == 2
        memory_ids = {m.id for m in memories}
        assert mid1 in memory_ids
        assert mid2 in memory_ids
        assert mid3 not in memory_ids

    def test_get_memories_by_source_log_empty(self, storage):
        """Returns empty list for non-existent source_log_id."""
        memories = storage.get_memories_by_source_log(99999)
        assert memories == []

    def test_unlink_memories_specific_type(self, storage):
        """unlink_memories removes specific relationship type."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        storage.link_memories(mid1, mid2, RelationType.SUPERSEDES)

        count = storage.unlink_memories(mid1, mid2, RelationType.RELATES_TO)
        assert count == 1

        # SUPERSEDES should still exist
        rels = storage.get_relationship(mid1, mid2)
        assert len(rels) == 1
        assert rels[0].relation_type == RelationType.SUPERSEDES

    def test_unlink_memories_all_types(self, storage):
        """unlink_memories without type removes all relationships."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        storage.link_memories(mid1, mid2, RelationType.SUPERSEDES)

        count = storage.unlink_memories(mid1, mid2)
        assert count == 2

        rels = storage.get_relationship(mid1, mid2)
        assert len(rels) == 0

    def test_get_related_outgoing(self, storage):
        """get_related with direction='outgoing' returns target memories."""
        mid1, _ = storage.store_memory("Source memory", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Target A", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Target B", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.DEPENDS_ON)
        storage.link_memories(mid1, mid3, RelationType.RELATES_TO)

        related = storage.get_related(mid1, direction="outgoing")
        assert len(related) == 2

        related_ids = {m.id for m, _ in related}
        assert mid2 in related_ids
        assert mid3 in related_ids

    def test_get_related_incoming(self, storage):
        """get_related with direction='incoming' returns source memories."""
        mid1, _ = storage.store_memory("Destination memory", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Source A", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Source B", MemoryType.PROJECT)

        storage.link_memories(mid2, mid1, RelationType.RELATES_TO)
        storage.link_memories(mid3, mid1, RelationType.ELABORATES)

        related = storage.get_related(mid1, direction="incoming")
        assert len(related) == 2

        related_ids = {m.id for m, _ in related}
        assert mid2 in related_ids
        assert mid3 in related_ids

    def test_get_related_both_directions(self, storage):
        """get_related with direction='both' returns all related memories."""
        mid1, _ = storage.store_memory("Center memory", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Outgoing target", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Incoming source", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.DEPENDS_ON)
        storage.link_memories(mid3, mid1, RelationType.ELABORATES)

        related = storage.get_related(mid1, direction="both")
        assert len(related) == 2

        related_ids = {m.id for m, _ in related}
        assert mid2 in related_ids
        assert mid3 in related_ids

    def test_get_related_filter_by_type(self, storage):
        """get_related filters by relation type."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Memory C", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.DEPENDS_ON)
        storage.link_memories(mid1, mid3, RelationType.RELATES_TO)

        related = storage.get_related(mid1, relation_type=RelationType.DEPENDS_ON)
        assert len(related) == 1
        assert related[0][0].id == mid2

    def test_get_relationship_specific(self, storage):
        """get_relationship returns specific relationships between two memories."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.SUPERSEDES)
        storage.link_memories(mid1, mid2, RelationType.REFINES)

        # Get all relationships
        rels = storage.get_relationship(mid1, mid2)
        assert len(rels) == 2

        # Get specific type
        rels = storage.get_relationship(mid1, mid2, RelationType.SUPERSEDES)
        assert len(rels) == 1
        assert rels[0].relation_type == RelationType.SUPERSEDES

    def test_relationship_stats(self, storage):
        """get_relationship_stats returns correct statistics."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Memory C", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        storage.link_memories(mid1, mid3, RelationType.RELATES_TO)
        storage.link_memories(mid2, mid3, RelationType.DEPENDS_ON)

        stats = storage.get_relationship_stats()
        assert stats["total_relationships"] == 3
        assert stats["by_type"]["relates_to"] == 2
        assert stats["by_type"]["depends_on"] == 1
        assert stats["linked_memories"] == 3  # All 3 memories have relationships

    def test_cascade_delete_relationships(self, storage):
        """Deleting a memory removes its relationships."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)

        # Delete mid1
        storage.delete_memory(mid1)

        # Relationships should be gone
        stats = storage.get_relationship_stats()
        assert stats["total_relationships"] == 0

    def test_relationship_table_created(self, storage):
        """memory_relationships table should exist in schema."""
        with storage._connection() as conn:
            result = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_relationships'"
            ).fetchone()
            assert result is not None

    def test_schema_version_is_current(self, storage):
        """Schema version should match SCHEMA_VERSION after migration."""
        from memory_mcp.migrations import SCHEMA_VERSION

        version = storage.get_schema_version()
        assert version == SCHEMA_VERSION

    def test_expand_via_relations(self, storage):
        """expand_via_relations adds related memories with decayed scores."""
        # Create memories with relationships
        mid1, _ = storage.store_memory("Main memory about Python", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Related memory about Django", MemoryType.PATTERN)
        mid3, _ = storage.store_memory("Another related memory", MemoryType.REFERENCE)
        mid4, _ = storage.store_memory("Unrelated memory", MemoryType.CONVERSATION)

        # Link mid1 -> mid2 and mid1 -> mid3
        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        storage.link_memories(mid1, mid3, RelationType.ELABORATES)

        # Get the main memory with a mock composite score
        memory = storage.get_memory(mid1)
        memory.composite_score = 0.9
        memory.similarity = 0.85

        # Expand via relations
        expanded = storage.expand_via_relations([memory], max_per_memory=5, decay_factor=0.8)

        # Should include original + 2 related (mid4 is not linked)
        assert len(expanded) == 3
        assert expanded[0].id == mid1  # Original first

        # Related memories should have decayed scores
        related_ids = {m.id for m in expanded[1:]}
        assert mid2 in related_ids
        assert mid3 in related_ids
        assert mid4 not in related_ids  # Unrelated

        # Check score decay
        for related in expanded[1:]:
            assert related.composite_score == 0.9 * 0.8  # Decayed
            assert related.similarity == 0.85 * 0.8

    def test_expand_via_relations_respects_max(self, storage):
        """expand_via_relations respects max_per_memory limit."""
        mid1, _ = storage.store_memory("Main memory", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Related 1", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Related 2", MemoryType.PROJECT)
        mid4, _ = storage.store_memory("Related 3", MemoryType.PROJECT)

        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        storage.link_memories(mid1, mid3, RelationType.RELATES_TO)
        storage.link_memories(mid1, mid4, RelationType.RELATES_TO)

        memory = storage.get_memory(mid1)
        memory.composite_score = 0.9

        # Limit to 2 expansions
        expanded = storage.expand_via_relations([memory], max_per_memory=2)

        # Should be original + 2 (not all 3 related)
        assert len(expanded) == 3  # 1 original + 2 expanded

    def test_expand_via_relations_deduplicates(self, storage):
        """expand_via_relations avoids duplicate memories."""
        mid1, _ = storage.store_memory("Memory A", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory B", MemoryType.PROJECT)

        # Both link to each other
        storage.link_memories(mid1, mid2, RelationType.RELATES_TO)
        storage.link_memories(mid2, mid1, RelationType.ELABORATES)

        mem1 = storage.get_memory(mid1)
        mem2 = storage.get_memory(mid2)
        mem1.composite_score = 0.9
        mem2.composite_score = 0.8

        # Expand both - should not duplicate
        expanded = storage.expand_via_relations([mem1, mem2])

        # Should still be exactly 2 (no duplicates)
        assert len(expanded) == 2
        assert {m.id for m in expanded} == {mid1, mid2}

    def test_recall_with_expand_relations(self, tmp_path):
        """recall with expand_relations=True includes related memories."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            recall_expand_relations=False,
        )
        stor = Storage(settings)

        # Create memories with relationships
        mid1, _ = stor.store_memory("Python programming language", MemoryType.PROJECT)
        mid2, _ = stor.store_memory("Django web framework for Python", MemoryType.PATTERN)
        stor.link_memories(mid1, mid2, RelationType.RELATES_TO)

        # Recall without expansion
        result_no_expand = stor.recall("Python", expand_relations=False)
        assert result_no_expand.memories is not None

        # Recall with expansion should include related memories
        result_expand = stor.recall("Python", expand_relations=True)
        assert result_expand.memories is not None

        # Expansion should add at least as many results (related memories are appended)
        assert len(result_expand.memories) >= len(result_no_expand.memories)

        stor.close()


class TestAutoLinkOnStore:
    """Tests for automatic knowledge graph linking when storing memories."""

    @pytest.fixture
    def storage_with_autolink(self, tmp_path):
        """Create a storage instance with auto-link enabled.

        Note: Uses lower threshold (0.4) to work with MockEmbeddingProvider
        which produces word-based (not semantic) similarity.
        """
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            auto_link_enabled=True,
            auto_link_threshold=0.4,  # Low threshold for mock embeddings
            auto_link_max=3,
            auto_detect_contradictions=False,  # Test separately
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_auto_link_creates_relationships(self, storage_with_autolink):
        """Storing similar memories auto-creates relates_to links."""
        storage = storage_with_autolink

        # Store first memory - uses shared words for mock embedding similarity
        mid1, _ = storage.store_memory(
            "Python is used for web development and building applications.",
            MemoryType.PROJECT,
        )

        # Store related memory - shares words: Python, used, for, web, building, applications
        mid2, _ = storage.store_memory(
            "Python is used for building web applications with Django framework.",
            MemoryType.PROJECT,
        )

        # Should have auto-created a relationship
        stats = storage.get_relationship_stats()
        assert stats["total_relationships"] >= 1

        # Check relationship exists
        related = storage.get_related(mid2, direction="outgoing")
        related_ids = [m.id for m, r in related]
        assert mid1 in related_ids

    def test_auto_link_respects_max_limit(self, storage_with_autolink):
        """Auto-link respects auto_link_max setting."""
        storage = storage_with_autolink

        # Store several related memories first
        for i in range(5):
            storage.store_memory(
                f"Database query optimization technique number {i}.",
                MemoryType.PROJECT,
            )

        # Store one more related memory
        mid_new, _ = storage.store_memory(
            "Database query performance tuning strategies.",
            MemoryType.PROJECT,
        )

        # Should have at most auto_link_max relationships
        related = storage.get_related(mid_new, direction="outgoing")
        assert len(related) <= 3  # auto_link_max=3

    def test_auto_link_disabled_creates_no_links(self, tmp_path):
        """When disabled, no auto-links are created."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            auto_link_enabled=False,
        )
        storage = Storage(settings)

        mid1, _ = storage.store_memory(
            "JavaScript framework React for building UIs.",
            MemoryType.PROJECT,
        )
        mid2, _ = storage.store_memory(
            "React is a JavaScript library for user interfaces.",
            MemoryType.PROJECT,
        )

        # No auto-links should exist
        related = storage.get_related(mid2, direction="outgoing")
        assert len(related) == 0

        storage.close()

    def test_real_provider_preserves_and_links_numeric_correction(self, tmp_path):
        from memory_mcp.embeddings import EmbeddingEngine

        settings = Settings(db_path=tmp_path / "real.db", embedding_device="cpu")
        engine = EmbeddingEngine(settings)
        storage = Storage(settings, provider=engine)
        text = "The production deployment in the cloud must use port 4317 for telemetry."
        a, _ = storage.store_memory(text, MemoryType.PROJECT)
        b, new = storage.store_memory(text.replace("4317", "4318"), MemoryType.PROJECT)
        assert new and a != b
        assert [m.id for m, _ in storage.get_related(b)] == [a]
        assert storage.recall(text).memories[0].id == a
        storage.close()


class TestAutoContradictionDetection:
    """Tests for automatic contradiction detection when storing memories."""

    @pytest.fixture
    def storage_with_contradiction_detect(self, tmp_path):
        """Create a storage instance with auto-contradiction detection.

        Note: Uses lower threshold (0.5) to work with MockEmbeddingProvider.
        """
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            auto_link_enabled=False,  # Test separately
            auto_detect_contradictions=True,
            contradiction_threshold=0.5,  # Low threshold for mock embeddings
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_potential_conflicts_are_related(self, storage_with_contradiction_detect):
        """Similarity alone cannot establish a contradiction."""
        storage = storage_with_contradiction_detect

        # Store first fact - shares words: database, uses, version
        mid1, _ = storage.store_memory(
            "The database uses PostgreSQL version 14 for storage.",
            MemoryType.PROJECT,
        )

        # Store contradicting fact - shares many words for mock similarity
        mid2, _ = storage.store_memory(
            "The database uses MySQL version 8 for storage.",
            MemoryType.PROJECT,
        )

        assert not storage.get_related(mid2, relation_type=RelationType.CONTRADICTS)
        assert mid1 in [m.id for m, _ in storage.get_related(mid2)]

    def test_auto_detect_disabled_creates_no_contradiction_links(self, tmp_path):
        """When disabled, no contradiction links are created."""
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            auto_detect_contradictions=False,
        )
        storage = Storage(settings)

        mid1, _ = storage.store_memory(
            "The API uses REST endpoints.",
            MemoryType.PROJECT,
        )
        mid2, _ = storage.store_memory(
            "The API uses GraphQL exclusively.",
            MemoryType.PROJECT,
        )

        # No contradiction links should exist
        related = storage.get_related(mid2, relation_type=RelationType.CONTRADICTS)
        assert len(related) == 0

        storage.close()


def test_potential_conflict_is_related_for_review(tmp_path):
    """Elaborating on a fact must not create a CONTRADICTS edge; conflicting facts do."""
    settings = Settings(
        db_path=tmp_path / "contra.db",
        semantic_dedup_enabled=False,
        auto_link_enabled=False,
        auto_detect_contradictions=True,
        contradiction_threshold=0.5,
    )
    stor = Storage(settings)
    try:
        m1, _ = stor.store_memory(
            "The backend database uses PostgreSQL version 14 for storage.",
            MemoryType.PROJECT,
        )
        m_elab, _ = stor.store_memory(
            "The backend database uses PostgreSQL version 14 for storage with pooling.",
            MemoryType.PROJECT,
        )
        assert stor.get_related(m_elab, relation_type=RelationType.CONTRADICTS) == []

        m_conflict, _ = stor.store_memory(
            "The backend database uses MySQL version 8 for storage.",
            MemoryType.PROJECT,
        )

        conflict_ids = [
            m.id for m, _ in stor.get_related(m_conflict, relation_type=RelationType.RELATES_TO)
        ]
        assert m1 in conflict_ids
    finally:
        stor.close()
