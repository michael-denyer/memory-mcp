import json
import sqlite3

import pytest
from click.testing import CliRunner

from memory_mcp.cli import cli
from memory_mcp.embeddings import MockEmbeddingProvider
from memory_mcp.storage import EmbeddingDimensionError, MemoryType, SchemaVersionError, Storage


def test_rejected_schema_never_publishes_connection(temp_settings):
    s = Storage(temp_settings)
    with s.transaction() as conn:
        conn.execute("INSERT INTO schema_version(version) VALUES (999)")
    s.close()
    for _ in range(2):
        with pytest.raises(SchemaVersionError):
            s.store_memory("test", MemoryType.PROJECT)
        assert s._conn is None
    with pytest.raises(SchemaVersionError):
        s.rebuild_vectors()


@pytest.mark.parametrize("version", [18, 19])
def test_old_promotions_and_output_history_survive_reopens(temp_settings, version):
    s = Storage(temp_settings)
    mid, _ = s.store_memory("legacy", MemoryType.PROJECT)
    with s.transaction() as conn:
        conn.execute("UPDATE schema_version SET version=? WHERE version>=20", (version,))
        conn.execute("CREATE TABLE output_log(content TEXT)")
        conn.execute(
            "UPDATE memories SET is_hot=1, promotion_source='mined_approved' WHERE id=?", (mid,)
        )
    for _ in range(2):
        s.close()
        assert s.get_hot_cache()[0].promotion_source.value == "mined_approved"
        with s._connection() as conn:
            assert conn.execute("SELECT count(*) FROM output_log").fetchone()[0] == 0
    s.close()


def test_promotion_is_atomic_and_counts_are_shared(temp_settings):
    temp_settings.promoted_max_items = 1
    first, second = Storage(temp_settings), Storage(temp_settings)
    first.store_memory("original", MemoryType.PROJECT, is_hot=True)
    first.store_memory("replacement", MemoryType.PROJECT)
    second.get_hot_cache_metrics()
    first.record_hot_cache_hit()
    second.record_hot_cache_hit()
    assert first.get_hot_cache_metrics().hits == 2

    def deny_promotion(op, table, col, *rest):
        if op == sqlite3.SQLITE_UPDATE and table == "memories" and col == "is_pinned":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with first._connection() as conn:
        conn.set_authorizer(deny_promotion)
        with pytest.raises(sqlite3.DatabaseError):
            first.promote_to_hot(2)
        conn.set_authorizer(None)
    assert second.get_memory(1).is_hot
    assert second.get_hot_cache_metrics().evictions == 0
    assert first.promote_to_hot(2)
    first.close()
    second.close()


def test_late_failure_and_concurrent_edit_leave_index_available(temp_settings, monkeypatch):
    s, writer = Storage(temp_settings), Storage(temp_settings)
    for text in ("old", "another"):
        s.store_memory(text, MemoryType.PROJECT)
    engine = s._embedding_engine
    embed = engine.embed_batch
    monkeypatch.setattr(
        engine, "embed_batch", lambda texts: [] if texts == ["another"] else embed(texts)
    )
    with pytest.raises(ValueError):
        s.rebuild_vectors(1)
    assert len(s.get_embeddings_for_memories([1, 2])) == 2

    def race(texts):
        writer.store_memory("new", MemoryType.PROJECT)
        return embed(texts)

    monkeypatch.setattr(engine, "embed_batch", race)
    with pytest.raises(RuntimeError, match="changed during rebuild"):
        s.rebuild_vectors()
    assert len(s.get_embeddings_for_memories([1, 2, 3])) == 3
    writer.close()
    s.close()


def test_cli_repair_changes_dimension_and_reports_failure(temp_settings, monkeypatch):
    s = Storage(temp_settings)
    s.store_memory("original", MemoryType.PROJECT)
    monkeypatch.setenv("MEMORY_MCP_DB_PATH", str(s.db_path))
    monkeypatch.setenv("MEMORY_MCP_EMBEDDING_DIM", "128")
    runner = CliRunner()
    args = ["--json", "db-rebuild-vectors"]
    failure = runner.invoke(cli, args)
    assert failure.exit_code == 1 and not json.loads(failure.stdout)["success"]
    assert s.get_embeddings_for_memories([1])[1].shape == (384,)
    monkeypatch.setattr(
        "memory_mcp.storage.core.EmbeddingEngine",
        lambda settings: MockEmbeddingProvider(settings.embedding_dim),
    )
    assert runner.invoke(cli, args).exit_code == 0
    with pytest.raises(EmbeddingDimensionError):
        s.store_memory("stale writer", MemoryType.PROJECT)
    s.close()
    other = Storage(
        temp_settings.model_copy(update={"embedding_dim": 128, "embedding_model": "other"})
    )
    with pytest.raises(EmbeddingDimensionError):
        other.get_schema_version()
    other.rebuild_vectors()
    assert other.get_embedding_model_info()["model"] == "other"
    other.close()


def test_index_switch_rollback_restores_sqlite_vec_table(temp_settings, monkeypatch):
    s = Storage(temp_settings)
    s.store_memory("recover", MemoryType.PROJECT)

    def fail_after_recreation(*args):
        raise RuntimeError("metadata failure")

    monkeypatch.setattr(s, "_set_embedding_model_info", fail_after_recreation)
    with pytest.raises(RuntimeError, match="metadata failure"):
        s.rebuild_vectors()
    assert s.recall("recover").memories[0].id == 1
    s.close()


def test_embedding_model_revision_persisted_validated_and_rebuilt(temp_settings):
    from memory_mcp.config import DEFAULT_EMBEDDING_MODEL_REVISION

    # Fresh DB records the effective default revision
    s = Storage(temp_settings)
    s.store_memory("pinned revision memory", MemoryType.PROJECT)
    info = s.get_embedding_model_info()
    assert info["revision"] == DEFAULT_EMBEDDING_MODEL_REVISION
    s.close()

    # Reopening with a different configured revision must fail validation
    other_rev = "deadbeef" * 5
    mismatched = Storage(temp_settings.model_copy(update={"embedding_model_revision": other_rev}))
    with pytest.raises(EmbeddingDimensionError, match="revision"):
        mismatched.get_schema_version()
    assert mismatched._conn is None

    # Explicitly unpinning a pinned index must also require rebuild
    unpinned = Storage(temp_settings.model_copy(update={"embedding_model_revision": ""}))
    with pytest.raises(EmbeddingDimensionError, match="revision"):
        unpinned.get_schema_version()

    # Rebuilding vectors records the new revision and allows normal access
    rebuild_result = mismatched.rebuild_vectors()
    assert rebuild_result["new_revision"] == other_rev
    assert mismatched.get_embedding_model_info()["revision"] == other_rev
    assert mismatched.recall("pinned revision").memories[0].id == 1
    mismatched.close()

    # Old default revision is now rejected against the rebuilt index
    old_rev_store = Storage(temp_settings)
    with pytest.raises(EmbeddingDimensionError, match="revision"):
        old_rev_store.get_schema_version()


def test_legacy_index_without_stored_revision_opens_and_pins_on_rebuild(temp_settings):
    from memory_mcp.config import DEFAULT_EMBEDDING_MODEL_REVISION

    s = Storage(temp_settings)
    s.store_memory("legacy vector entry", MemoryType.PROJECT)
    # Simulate a pre-pinning database that has model/dim metadata but no revision key
    with s.transaction() as conn:
        conn.execute("DELETE FROM metadata WHERE key = 'embedding_model_revision'")
    s.close()

    # Opening a legacy index with unknown revision must succeed cleanly
    reopened = Storage(temp_settings)
    try:
        assert reopened.get_embedding_model_info()["revision"] is None
        assert reopened.recall("legacy vector").memories[0].id == 1

        # Rebuilding pins the effective revision
        reopened.rebuild_vectors()
        assert reopened.get_embedding_model_info()["revision"] == DEFAULT_EMBEDDING_MODEL_REVISION
    finally:
        reopened.close()
