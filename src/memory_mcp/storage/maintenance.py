"""Maintenance operations mixin for Storage class."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime

from memory_mcp.logging import get_logger
from memory_mcp.migrations import get_vector_schema
from memory_mcp.models import AuditOperation, MemoryType, TrustReason
from memory_mcp.scoring import ensure_utc, utc_now

log = get_logger("storage.maintenance")


class MaintenanceMixin:
    """Mixin providing maintenance methods for Storage."""

    def vacuum(self) -> None:
        """Compact the database, reclaiming unused space."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("VACUUM")
            log.info("Database vacuumed")

    def analyze(self) -> None:
        """Update query planner statistics for better performance."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("ANALYZE")
            log.info("Database analyzed")

    def cleanup_old_injection_stamps(self, retention_days: int = 7) -> int:
        """Delete per-session injection stamp files older than retention_days."""
        stamp_dir = self.db_path.parent / "injected"
        if not stamp_dir.is_dir():
            return 0
        cutoff_ts = time.time() - retention_days * 86400
        removed = 0
        for entry in stamp_dir.iterdir():
            if not entry.is_file():
                continue
            try:
                if entry.stat().st_mtime < cutoff_ts:
                    entry.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        if removed > 0:
            log.info("Cleaned up {} old injection stamp file(s)", removed)
        return removed

    def run_periodic_hook_maintenance(self, min_interval_seconds: int = 3600) -> bool:
        """Run Stop-hook maintenance at most once per min_interval_seconds.

        Prevents the Stop hook from executing the O(N^2) injection co-occurrence
        query on every single Claude turn while keeping stale demotion,
        feedback promotion, and log retention automatic.
        """
        now = utc_now()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'last_hook_maintenance_at'"
            ).fetchone()
        if row and row["value"]:
            try:
                last_run = ensure_utc(datetime.fromisoformat(row["value"]))
                if (now - last_run).total_seconds() < min_interval_seconds:
                    return False
            except ValueError:
                pass

        self.demote_stale_hot_memories()
        self.improve_hot_cache_from_injections(dry_run=False)
        self.cleanup_old_injections(retention_days=7)
        self.cleanup_old_injection_stamps(retention_days=7)

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata (key, value)
                VALUES ('last_hook_maintenance_at', ?)
                """,
                (now.isoformat(),),
            )
        return True

    def maintenance(self) -> dict:
        """Run full maintenance: demotion, retention cleanups, decay, vacuum, analyze.

        Returns stats including demoted and cleaned counts.
        """
        with self._connection() as conn:
            size_before = os.path.getsize(self.db_path) if self.db_path.exists() else 0

        demoted_ids = self.demote_stale_hot_memories()
        injections_cleaned = self.cleanup_old_injections(retention_days=7)
        retrieval_events_cleaned = self.cleanup_old_retrieval_events(days=90)
        stale_cleanup = self.cleanup_stale_memories()
        sequences_decayed = self.decay_old_sequences()
        penalized_ids = self.penalize_low_utility_memories()
        stamps_cleaned = self.cleanup_old_injection_stamps(retention_days=7)

        self.cleanup_old_injections()
        self.cleanup_old_retrieval_events()
        self.cleanup_old_audit_logs()
        self.vacuum()
        self.analyze()

        with self._connection() as conn:
            size_after = os.path.getsize(self.db_path) if self.db_path.exists() else 0
            memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            vector_count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]

        result = {
            "size_before_bytes": size_before,
            "size_after_bytes": size_after,
            "bytes_reclaimed": size_before - size_after,
            "memory_count": memory_count,
            "vector_count": vector_count,
            "schema_version": self.get_schema_version(),
            "auto_demoted_count": len(demoted_ids),
            "auto_demoted_ids": demoted_ids,
            "injections_cleaned": injections_cleaned,
            "retrieval_events_cleaned": retrieval_events_cleaned,
            "stale_memories_deleted": stale_cleanup["total_deleted"],
            "sequences_decayed": sequences_decayed,
            "low_utility_penalized": len(penalized_ids),
            "injection_stamps_cleaned": stamps_cleaned,
        }

        with self.transaction() as conn:
            self._record_audit(
                conn,
                AuditOperation.MAINTENANCE,
                details=json.dumps(
                    {
                        "bytes_reclaimed": result["bytes_reclaimed"],
                        "demoted_count": len(demoted_ids),
                        "injections_cleaned": injections_cleaned,
                        "retrieval_events_cleaned": retrieval_events_cleaned,
                        "stale_memories_deleted": stale_cleanup["total_deleted"],
                        "sequences_decayed": sequences_decayed,
                        "low_utility_penalized": len(penalized_ids),
                        "injection_stamps_cleaned": stamps_cleaned,
                    }
                ),
            )

        return result

    def _get_retention_days(self, memory_type: MemoryType) -> int:
        """Get retention days for a memory type (0 = never expire)."""
        retention_map = {
            MemoryType.PROJECT: self.settings.retention_project_days,
            MemoryType.PATTERN: self.settings.retention_pattern_days,
            MemoryType.REFERENCE: self.settings.retention_reference_days,
            MemoryType.CONVERSATION: self.settings.retention_conversation_days,
            MemoryType.EPISODIC: self.settings.retention_episodic_days,
        }
        return retention_map.get(memory_type, 0)

    def cleanup_stale_memories(self) -> dict:
        """Delete memories that exceed their type-specific retention period.

        Only deletes memories that:
        - Have a non-zero retention policy
        - Haven't been accessed within the retention period
        - Are not in hot cache

        Returns dict with counts per type and total deleted.
        """
        deleted_counts: dict[str, int] = {}

        for mem_type in MemoryType:
            retention_days = self._get_retention_days(mem_type)
            if retention_days == 0:
                continue  # Never expire

            cutoff = f"-{retention_days} days"

            with self.transaction() as conn:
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
                    self.delete_memory(memory_id)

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
            with self.transaction() as conn:
                self._record_audit(
                    conn,
                    AuditOperation.CLEANUP_MEMORIES,
                    details=json.dumps({"deleted_by_type": deleted_counts, "total": total_deleted}),
                )

        return {
            "deleted_by_type": deleted_counts,
            "total_deleted": total_deleted,
        }

    def get_embedding_model_info(self) -> dict:
        """Get stored embedding model info for validation."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT key, value FROM metadata WHERE key IN ('embedding_model', 'embedding_dim')"
            ).fetchall()

        info = {row["key"]: row["value"] for row in rows}
        return {
            "model": info.get("embedding_model"),
            "dimension": int(info["embedding_dim"]) if "embedding_dim" in info else None,
        }

    def _set_embedding_model_info(
        self, conn: sqlite3.Connection, model: str, dimension: int
    ) -> None:
        """Store embedding model info using existing connection.

        Internal method that accepts an existing connection to avoid
        nested transactions when called from within another transaction.
        """
        conn.execute(
            """
            INSERT OR REPLACE INTO metadata (key, value)
            VALUES ('embedding_model', ?)
            """,
            (model,),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO metadata (key, value)
            VALUES ('embedding_dim', ?)
            """,
            (str(dimension),),
        )

    def set_embedding_model_info(self, model: str, dimension: int) -> None:
        """Store embedding model info for future validation."""
        with self.transaction() as conn:
            self._set_embedding_model_info(conn, model, dimension)

    def _replace_index(self, conn: sqlite3.Connection) -> dict:
        count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
        dim = self.settings.embedding_dim
        model = self.settings.embedding_model
        conn.execute("DROP TABLE memory_vectors")
        conn.execute(get_vector_schema(dim))
        self._set_embedding_model_info(conn, model, dim)
        return {"vectors_cleared": count, "new_dimension": dim, "new_model": model}

    def clear_vectors(self) -> dict:
        """Explicitly reset the index without removing memories."""
        with self._repair_connection() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._replace_index(conn)

    def rebuild_vectors(self, batch_size: int = 100) -> dict:
        """Embed a private snapshot, then replace the live index in one write."""
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        with self._repair_connection() as conn:
            conn.execute("""CREATE TEMP TABLE rebuild (
                id INTEGER PRIMARY KEY, content TEXT, content_hash TEXT, vector BLOB
            )""")
            try:
                with conn:
                    conn.execute("""INSERT INTO rebuild(id, content, content_hash)
                                    SELECT id, content, content_hash FROM memories""")
                total = self._stage_vectors(conn, batch_size)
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
                    result = self._replace_index(conn)
                    conn.execute("""INSERT INTO memory_vectors(rowid, embedding)
                                    SELECT id, vector FROM rebuild""")
            finally:
                conn.execute("DROP TABLE temp.rebuild")
        return {**result, "memories_total": total, "memories_embedded": total, "memories_failed": 0}

    def _stage_vectors(self, conn: sqlite3.Connection, batch_size: int) -> int:
        import numpy as np

        total = 0
        with conn:
            rows = conn.execute("SELECT id, content FROM rebuild ORDER BY id")
            try:
                while batch := rows.fetchmany(batch_size):
                    vectors = self._embedding_engine.embed_batch([row["content"] for row in batch])
                    for row, vector in zip(batch, vectors, strict=True):
                        vector = np.asarray(vector, dtype=np.float32)
                        if (
                            vector.shape != (self.settings.embedding_dim,)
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

    def penalize_low_utility_memories(self, min_retrievals: int = 5) -> list[int]:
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

        with self._connection() as conn:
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
            result = self.adjust_trust(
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
