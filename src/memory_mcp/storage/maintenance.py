"""Maintenance operations."""

from __future__ import annotations

import json
import os
import sqlite3

import numpy as np

from memory_mcp.logging import get_logger
from memory_mcp.migrations import get_vector_schema
from memory_mcp.models import AuditOperation, MemoryType, TrustReason
from memory_mcp.storage.audit import _record_audit, cleanup_old_audit_logs
from memory_mcp.storage.core import Database
from memory_mcp.storage.hot_cache import demote_stale_hot_memories
from memory_mcp.storage.injection_tracking import cleanup_old_injections
from memory_mcp.storage.memory_crud import delete_memory
from memory_mcp.storage.retrieval import cleanup_old_retrieval_events
from memory_mcp.storage.trust import adjust_trust

log = get_logger("storage.maintenance")


def vacuum(db: Database) -> None:
    """Compact the database, reclaiming unused space."""
    with db._lock:
        conn = db._get_connection()
        conn.execute("VACUUM")
        log.info("Database vacuumed")


def analyze(db: Database) -> None:
    """Update query planner statistics for better performance."""
    with db._lock:
        conn = db._get_connection()
        conn.execute("ANALYZE")
        log.info("Database analyzed")


def maintenance(db: Database) -> dict:
    """Run full maintenance: vacuum, analyze, and auto-demote stale hot memories.

    Returns stats including demoted count.
    """
    with db._connection() as conn:
        # Get size before
        size_before = os.path.getsize(db.db_path) if db.db_path.exists() else 0

    # Auto-demote stale hot memories (if enabled)
    demoted_ids = demote_stale_hot_memories(
        db,
    )

    cleanup_old_injections(
        db,
    )
    cleanup_old_retrieval_events(
        db,
    )
    cleanup_old_audit_logs(
        db,
    )
    vacuum(
        db,
    )
    analyze(
        db,
    )

    with db._connection() as conn:
        size_after = os.path.getsize(db.db_path) if db.db_path.exists() else 0
        memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        vector_count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]

    result = {
        "size_before_bytes": size_before,
        "size_after_bytes": size_after,
        "bytes_reclaimed": size_before - size_after,
        "memory_count": memory_count,
        "vector_count": vector_count,
        "schema_version": db.get_schema_version(),
        "auto_demoted_count": len(demoted_ids),
        "auto_demoted_ids": demoted_ids,
    }

    # Record maintenance audit entry
    with db.transaction() as conn:
        _record_audit(
            db,
            conn,
            AuditOperation.MAINTENANCE,
            details=json.dumps(
                {
                    "bytes_reclaimed": result["bytes_reclaimed"],
                    "demoted_count": len(demoted_ids),
                }
            ),
        )

    return result


def _get_retention_days(db: Database, memory_type: MemoryType) -> int:
    """Get retention days for a memory type (0 = never expire)."""
    retention_map = {
        MemoryType.PROJECT: db.settings.retention_project_days,
        MemoryType.PATTERN: db.settings.retention_pattern_days,
        MemoryType.REFERENCE: db.settings.retention_reference_days,
        MemoryType.CONVERSATION: db.settings.retention_conversation_days,
        MemoryType.EPISODIC: db.settings.retention_episodic_days,
    }
    return retention_map.get(memory_type, 0)


def cleanup_stale_memories(db: Database) -> dict:
    """Delete memories that exceed their type-specific retention period.

    Only deletes memories that:
    - Have a non-zero retention policy
    - Haven't been accessed within the retention period
    - Are not in hot cache

    Returns dict with counts per type and total deleted.
    """
    deleted_counts: dict[str, int] = {}

    for mem_type in MemoryType:
        retention_days = _get_retention_days(db, mem_type)
        if retention_days == 0:
            continue  # Never expire

        cutoff = f"-{retention_days} days"

        with db.transaction() as conn:
            # Find stale memories of this type
            rows = conn.execute(
                """
                SELECT id FROM memories
                WHERE memory_type = ?
                  AND is_hot = 0 AND is_pinned = 0
                  AND (last_accessed_at IS NULL
                       OR last_accessed_at < datetime('now', ?))
                  AND created_at < datetime('now', ?)
                """,
                (mem_type.value, cutoff, cutoff),
            ).fetchall()

            stale_ids = [row["id"] for row in rows]

            for memory_id in stale_ids:
                delete_memory(db, memory_id)

        if stale_ids:
            deleted_counts[mem_type.value] = len(stale_ids)
            log.info(
                "Cleaned up {} stale {} memories (retention: {} days)",
                len(stale_ids),
                mem_type.value,
                retention_days,
            )

    # Record summary audit entry
    total_deleted = sum(deleted_counts.values())
    if total_deleted > 0:
        with db.transaction() as conn:
            _record_audit(
                db,
                conn,
                AuditOperation.CLEANUP_MEMORIES,
                details=json.dumps({"deleted_by_type": deleted_counts, "total": total_deleted}),
            )

    return {
        "deleted_by_type": deleted_counts,
        "total_deleted": total_deleted,
    }


def get_embedding_model_info(db: Database) -> dict:
    """Get stored embedding model info for validation."""
    with db._connection() as conn:
        rows = conn.execute(
            "SELECT key, value FROM metadata WHERE key IN ('embedding_model', 'embedding_dim')"
        ).fetchall()

    info = {row["key"]: row["value"] for row in rows}
    return {
        "model": info.get("embedding_model"),
        "dimension": int(info["embedding_dim"]) if "embedding_dim" in info else None,
    }


def set_embedding_model_info(db: Database, model: str, dimension: int) -> None:
    """Store embedding model info for future validation."""
    with db.transaction() as conn:
        db._set_embedding_model_info(conn, model, dimension)


def _replace_index(db: Database, conn: sqlite3.Connection) -> dict:
    count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
    dim = db.settings.embedding_dim
    model = db.settings.embedding_model
    conn.execute("DROP TABLE memory_vectors")
    conn.execute(get_vector_schema(dim))
    db._set_embedding_model_info(conn, model, dim)
    return {"vectors_cleared": count, "new_dimension": dim, "new_model": model}


def clear_vectors(db: Database) -> dict:
    """Explicitly reset the index without removing memories."""
    with db._repair_connection() as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        return _replace_index(db, conn)


def rebuild_vectors(db: Database, batch_size: int = 100) -> dict:
    """Embed a private snapshot, then replace the live index in one write."""
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    with db._repair_connection() as conn:
        conn.execute("""CREATE TEMP TABLE rebuild (
            id INTEGER PRIMARY KEY, content TEXT, content_hash TEXT, vector BLOB
        )""")
        try:
            with conn:
                conn.execute("""INSERT INTO rebuild(id, content, content_hash)
                                SELECT id, content, content_hash FROM memories""")
            total = _stage_vectors(db, conn, batch_size)
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                changed = conn.execute("""
                    SELECT 1 FROM memories m LEFT JOIN rebuild r ON m.id=r.id
                    WHERE r.id IS NULL OR m.content_hash IS NOT r.content_hash
                        OR m.content IS NOT r.content
                    UNION ALL
                    SELECT 1 FROM rebuild r LEFT JOIN memories m ON m.id=r.id
                    WHERE m.id IS NULL LIMIT 1
                """).fetchone()
                if changed:
                    raise RuntimeError("Memories changed during rebuild. Retry the operation.")
                result = _replace_index(db, conn)
                conn.execute("""INSERT INTO memory_vectors(rowid, embedding)
                                SELECT id, vector FROM rebuild""")
        finally:
            conn.execute("DROP TABLE temp.rebuild")
    return {**result, "memories_total": total, "memories_embedded": total, "memories_failed": 0}


def _stage_vectors(db: Database, conn: sqlite3.Connection, batch_size: int) -> int:
    total = 0
    with conn:
        rows = conn.execute("SELECT id, content FROM rebuild ORDER BY id")
        try:
            while batch := rows.fetchmany(batch_size):
                vectors = db._embedding_engine.embed_batch([row["content"] for row in batch])
                for row, vector in zip(batch, vectors, strict=True):
                    vector = np.asarray(vector, dtype=np.float32)
                    if (
                        vector.shape != (db.settings.embedding_dim,)
                        or not np.isfinite(vector).all()
                    ):
                        raise ValueError(f"Invalid vector for memory {row['id']}")
                    conn.execute(
                        "UPDATE rebuild SET vector=? WHERE id=?", (vector.tobytes(), row["id"])
                    )
                total += len(batch)
        finally:
            rows.close()
    return total


def penalize_low_utility_memories(db: Database, min_retrievals: int = 5) -> list[int]:
    """Apply trust penalty to memories with poor helpfulness.

    Finds memories that have been retrieved at least min_retrievals times
    but never marked as used, and applies a LOW_UTILITY trust penalty.

    This helps demote memories that are frequently returned but never helpful,
    reducing their ranking in future recalls.

    Args:
        min_retrievals: Minimum retrieved_count to consider (default 5)

    Returns:
        List of memory IDs that were penalized
    """
    penalized_ids = []

    with db._connection() as conn:
        # Find low-utility memories: retrieved enough times but never used
        rows = conn.execute(
            """
            SELECT id FROM memories
            WHERE retrieved_count >= ?
              AND used_count = 0
            """,
            (min_retrievals,),
        ).fetchall()

    for row in rows:
        memory_id = row["id"]
        result = adjust_trust(
            db,
            memory_id,
            reason=TrustReason.LOW_UTILITY,
            note=f"retrieved {min_retrievals}+ times but never used",
        )
        if result is not None:
            penalized_ids.append(memory_id)

    if penalized_ids:
        log.info(
            "Penalized {} low-utility memories (retrieved >= {} times, used = 0)",
            len(penalized_ids),
            min_retrievals,
        )

    return penalized_ids
