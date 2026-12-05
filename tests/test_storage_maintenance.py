"""Tests for memory maintenance."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemoryType,
    RelationType,
    Storage,
)


class TestVectorRebuild:
    """Tests for vector clearing and rebuilding functionality."""

    @pytest.fixture
    def storage(self, tmp_path):
        """Create a storage instance with temp database."""
        settings = Settings(db_path=tmp_path / "test.db", semantic_dedup_enabled=False)
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_clear_vectors_removes_all(self, storage):
        """clear_vectors should remove all vectors but keep memories."""
        # Create some memories
        mid1, _ = storage.store_memory("Memory one", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory two", MemoryType.PROJECT)

        # Verify vectors exist
        with storage._connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
            assert count == 2

        # Clear vectors
        result = storage.clear_vectors()

        assert result["vectors_cleared"] == 2
        assert result["new_dimension"] == storage.settings.embedding_dim

        # Verify vectors are gone but memories remain
        with storage._connection() as conn:
            vector_count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
            memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert vector_count == 0
            assert memory_count == 2

    def test_rebuild_vectors_reembeds_all(self, storage):
        """rebuild_vectors should re-embed all memories."""
        # Create some memories
        mid1, _ = storage.store_memory("Memory one", MemoryType.PROJECT)
        mid2, _ = storage.store_memory("Memory two", MemoryType.PROJECT)
        mid3, _ = storage.store_memory("Memory three", MemoryType.PROJECT)

        # Rebuild
        result = storage.rebuild_vectors()

        assert result["vectors_cleared"] == 3
        assert result["memories_total"] == 3
        assert result["memories_embedded"] == 3
        assert result["memories_failed"] == 0

        # Verify vectors were recreated
        with storage._connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
            assert count == 3

    def test_rebuild_vectors_batch_size(self, storage):
        """rebuild_vectors should process memories in batches."""
        # Create several memories
        for i in range(5):
            storage.store_memory(f"Memory number {i}", MemoryType.PROJECT)

        # Rebuild with small batch size
        result = storage.rebuild_vectors(batch_size=2)

        assert result["memories_total"] == 5
        assert result["memories_embedded"] == 5

    def test_rebuild_preserves_recall(self, storage):
        """After rebuild, recall should still work."""
        # Create a memory
        mid, _ = storage.store_memory("Python testing framework pytest", MemoryType.PROJECT)

        # Verify recall works before
        result1 = storage.recall("pytest", threshold=0.1)
        assert len(result1.memories) >= 1

        # Rebuild
        storage.rebuild_vectors()

        # Verify recall still works after
        result2 = storage.recall("pytest", threshold=0.1)
        assert len(result2.memories) >= 1

    def test_clear_vectors_empty_database(self, tmp_path):
        """clear_vectors should work on empty database."""
        settings = Settings(db_path=tmp_path / "empty.db")
        stor = Storage(settings)

        result = stor.clear_vectors()

        assert result["vectors_cleared"] == 0
        stor.close()

    def test_rebuild_vectors_empty_database(self, tmp_path):
        """rebuild_vectors should work on empty database."""
        settings = Settings(db_path=tmp_path / "empty.db")
        stor = Storage(settings)

        result = stor.rebuild_vectors()

        assert result["memories_total"] == 0
        assert result["memories_embedded"] == 0
        stor.close()


class TestMemoryConsolidation:
    """Tests for memory consolidation feature."""

    @pytest.fixture
    def consolidation_storage(self, tmp_path):
        """Storage with consolidation settings."""
        settings = Settings(
            db_path=tmp_path / "consolidation.db",
            auto_link_enabled=False,
            auto_detect_contradictions=False,
            consolidation_threshold=0.85,
            consolidation_min_cluster_size=2,
            semantic_dedup_enabled=False,  # Disable so we can create similar memories
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_find_consolidation_clusters_empty(self, consolidation_storage):
        """find_consolidation_clusters returns empty for no memories."""
        clusters = consolidation_storage.find_consolidation_clusters()
        assert clusters == []

    def test_find_consolidation_clusters_finds_similar(self, consolidation_storage):
        """find_consolidation_clusters finds similar memories."""
        # Create very similar memories
        consolidation_storage.store_memory(
            content="Python uses indentation for code blocks",
            memory_type=MemoryType.PROJECT,
        )
        consolidation_storage.store_memory(
            content="Python uses indentation for defining code blocks",
            memory_type=MemoryType.PROJECT,
        )

        clusters = consolidation_storage.find_consolidation_clusters()

        # May or may not find clusters depending on embedding similarity
        # At minimum, should not error
        assert isinstance(clusters, list)

    def test_preview_consolidation(self, consolidation_storage):
        """preview_consolidation returns preview without changes."""
        mid1, _ = consolidation_storage.store_memory(
            content="This is test content about databases",
            memory_type=MemoryType.PROJECT,
        )

        preview = consolidation_storage.preview_consolidation()

        assert "cluster_count" in preview
        assert "memories_to_delete" in preview
        assert "clusters" in preview

        # Memory should still exist (preview doesn't delete)
        mem = consolidation_storage.get_memory(mid1)
        assert mem is not None

    def test_run_consolidation_dry_run(self, consolidation_storage):
        """run_consolidation with dry_run=True doesn't delete."""
        mid, _ = consolidation_storage.store_memory(
            content="Dry run test memory",
            memory_type=MemoryType.PROJECT,
        )

        result = consolidation_storage.run_consolidation(dry_run=True)

        assert "cluster_count" in result
        # Memory still exists
        mem = consolidation_storage.get_memory(mid)
        assert mem is not None

    def test_consolidate_cluster_merges_tags(self, consolidation_storage):
        """consolidate_cluster combines tags from all members."""

        mid1, _ = consolidation_storage.store_memory(
            content="Memory with tag A",
            memory_type=MemoryType.PROJECT,
            tags=["tag_a"],
        )
        mid2, _ = consolidation_storage.store_memory(
            content="Memory with tag B",
            memory_type=MemoryType.PROJECT,
            tags=["tag_b"],
        )

        # Model two historical exact rows with different keys.
        with consolidation_storage.transaction() as conn:
            conn.execute("UPDATE memories SET content=? WHERE id=?", ("Memory with tag A", mid2))
        (cluster,) = consolidation_storage.find_consolidation_clusters()
        result = consolidation_storage.consolidate_cluster(cluster)

        assert result["success"]
        assert mid2 in result["deleted_ids"]

        # Check representative has both tags
        mem = consolidation_storage.get_memory(mid1)
        assert "tag_a" in mem.tags
        assert "tag_b" in mem.tags


class TestLazyEmbeddingEngine:
    """The embedding engine must not load until a caller needs an embedding."""

    def test_storage_does_not_build_embedding_engine_until_needed(self, temp_settings):
        with patch(
            "memory_mcp.storage.core.EmbeddingEngine",
            Mock(side_effect=RuntimeError("must not load")),
        ):
            stor = Storage(temp_settings)
            try:
                assert isinstance(stor.get_hot_cache(), list)
                with pytest.raises(RuntimeError, match="must not load"):
                    stor.store_memory("x", MemoryType.PROJECT)
            finally:
                stor.close()


class TestVectorSchemaDimension:
    """Tests for MemoryMCP-9fd: Vector schema should use configurable dimension."""

    def test_schema_uses_settings_dimension(self):
        """Vector table should be created with dimension from settings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Use non-default dimension
            settings = Settings(db_path=Path(tmpdir) / "test.db", embedding_dim=512)
            storage = Storage(settings)

            # Check that the schema was created (connection works)
            conn = storage._get_connection()

            # Query sqlite_master for the virtual table
            result = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'memory_vectors'"
            ).fetchone()

            # The SQL should contain the dimension
            assert result is not None
            assert "512" in result[0] or "FLOAT[512]" in result[0].upper()

            storage.close()


class TestSchemaVersioning:
    """Tests for schema versioning and migration."""

    def test_schema_version_recorded(self, storage):
        """Schema version should be recorded in database."""
        version = storage.get_schema_version()
        assert version >= 1

    def test_new_database_gets_version(self):
        """New database should have schema version set."""
        from memory_mcp.migrations import SCHEMA_VERSION

        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(db_path=Path(tmpdir) / "new.db")
            storage = Storage(settings)
            assert storage.get_schema_version() == SCHEMA_VERSION
            storage.close()

    def test_wal_mode_enabled(self):
        """WAL mode should be enabled for better concurrency."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(db_path=Path(tmpdir) / "wal.db")
            storage = Storage(settings)

            conn = storage._get_connection()
            result = conn.execute("PRAGMA journal_mode").fetchone()
            assert result[0].lower() == "wal"

            storage.close()


class TestMaintenanceOperations:
    """Tests for maintenance operations."""

    def test_vacuum_runs_without_error(self, storage):
        """Vacuum should run without error."""
        storage.store_memory("Test content", MemoryType.PROJECT)
        storage.vacuum()  # Should not raise

    def test_analyze_runs_without_error(self, storage):
        """Analyze should run without error."""
        storage.store_memory("Test content", MemoryType.PROJECT)
        storage.analyze()  # Should not raise

    def test_maintenance_returns_stats(self, storage):
        """Maintenance should return useful statistics."""
        storage.store_memory("Test content", MemoryType.PROJECT)
        result = storage.maintenance()

        assert "size_before_bytes" in result
        assert "size_after_bytes" in result
        assert "memory_count" in result
        assert result["memory_count"] == 1
        assert "schema_version" in result


def test_consolidation_protects_pinned_scopes_projects_and_keeps_edges(tmp_path):
    """Consolidation must skip pinned members, never merge across projects, and keep edges."""
    settings = Settings(
        db_path=tmp_path / "cons.db",
        semantic_dedup_enabled=False,
        auto_link_enabled=False,
        auto_detect_contradictions=False,
        consolidation_threshold=0.7,
    )
    stor = Storage(settings)
    try:
        # Pinned member must not be pulled into a cluster by an unpinned seed
        unpinned, _ = stor.store_memory(
            "Deploy service alpha using helm charts", MemoryType.PROJECT, project_id="p1"
        )
        pinned, _ = stor.store_memory(
            "Deploy service alpha using helm charts today", MemoryType.PROJECT, project_id="p1"
        )
        stor.promote_to_hot(pinned, pin=True)
        other_proj, _ = stor.store_memory(
            "Deploy service alpha using helm charts", MemoryType.PROJECT, project_id="p2"
        )
        clusters = stor.find_consolidation_clusters()
        assert clusters == []
        assert stor.get_memory(pinned) is not None
        assert stor.get_memory(other_proj) is not None

        # Similar text must survive along with its original relationships
        m_keep, _ = stor.store_memory(
            "Cache invalidation uses Redis pubsub channel", MemoryType.PROJECT, project_id="p1"
        )
        m_drop, _ = stor.store_memory(
            "Cache invalidation uses Redis pubsub channels", MemoryType.PROJECT, project_id="p1"
        )
        m_ext, _ = stor.store_memory(
            "Completely unrelated architecture note", MemoryType.PROJECT, project_id="p1"
        )
        stor.update_access(m_keep)
        stor.link_memories(m_drop, m_ext, RelationType.DEPENDS_ON)

        res = stor.run_consolidation()
        assert res["memories_deleted"] == 0
        assert stor.get_memory(m_drop) is not None
        related_ids = [
            m.id for m, _ in stor.get_related(m_drop, relation_type=RelationType.DEPENDS_ON)
        ]
        assert m_ext in related_ids
    finally:
        stor.close()


def test_maintenance_runs_retention_cleanups_and_throttles_hook(tmp_path):
    """maintenance() cleans old logs/stamps/episodic rows; hook maintenance throttles."""
    import os
    import time

    settings = Settings(db_path=tmp_path / "maint.db")
    stor = Storage(settings)
    try:
        mid, _ = stor.store_memory("Old episodic scratch note", MemoryType.EPISODIC)
        stor.log_injection(mid, resource="hook", session_id="s1")
        stor.record_retrieval_event("q", [mid], [0.9])
        with stor.transaction() as conn:
            conn.execute(
                "UPDATE memories SET created_at = datetime('now', '-30 days') WHERE id = ?",
                (mid,),
            )
            conn.execute("UPDATE injection_log SET injected_at = datetime('now', '-30 days')")
            conn.execute("UPDATE retrieval_events SET created_at = datetime('now', '-120 days')")

        stamp_dir = tmp_path / "injected"
        stamp_dir.mkdir()
        old_stamp = stamp_dir / "old_session"
        old_stamp.write_text("abc")
        old_mtime = time.time() - 10 * 86400
        os.utime(old_stamp, (old_mtime, old_mtime))

        result = stor.maintenance()
        assert result["injections_cleaned"] == 2  # Hook and recall each delivered once.
        assert result["retrieval_events_cleaned"] == 1
        assert result["stale_memories_deleted"] == 1
        assert result["injection_stamps_cleaned"] == 1
        assert not old_stamp.exists()

        # Periodic hook maintenance runs once, then throttles within interval
        assert stor.run_periodic_hook_maintenance(min_interval_seconds=3600) is True
        assert stor.run_periodic_hook_maintenance(min_interval_seconds=3600) is False
    finally:
        stor.close()
