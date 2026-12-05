"""Maintenance operations mixin for Storage class."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime

from memory_mcp.logging import get_logger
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
                      AND is_hot = 0
                      AND (last_accessed_at IS NULL
                           OR last_accessed_at < datetime('now', ?))
                      AND created_at < datetime('now', ?)
                    """,
                    (mem_type.value, cutoff, cutoff),
                ).fetchall()

                stale_ids = [row["id"] for row in rows]

            # Delete outside transaction to avoid long locks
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

    def clear_vectors(self) -> dict:
        """Clear all vectors from the database.

        Drops and recreates the vector table with current dimension.
        Memories are preserved but will have no vectors until rebuild.

        Returns:
            Stats about vectors cleared.
        """
        with self.transaction() as conn:
            # Count existing vectors
            count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]

            # Drop and recreate with current dimension
            # Use same schema as original (implicit rowid) for JOIN compatibility
            conn.execute("DROP TABLE IF EXISTS memory_vectors")
            dim = self.settings.embedding_dim
            conn.execute(
                f"""
                CREATE VIRTUAL TABLE memory_vectors USING vec0(
                    embedding FLOAT[{dim}]
                )
                """
            )

            # Update stored model info (using internal method to avoid nested transaction)
            model = self.settings.embedding_model
            self._set_embedding_model_info(conn, model, dim)

            log.info("Cleared {} vectors, recreated table with dimension {}", count, dim)

            return {
                "vectors_cleared": count,
                "new_dimension": dim,
                "new_model": model,
            }

    def rebuild_vectors(self, batch_size: int = 100) -> dict:
        """Rebuild all vectors by re-embedding memories.

        Clears existing vectors and re-embeds all memories with the current
        embedding model. This is useful when changing embedding models or
        fixing dimension mismatches.

        Args:
            batch_size: Number of memories to embed per batch.

        Returns:
            Stats about the rebuild operation.
        """
        # First clear existing vectors
        clear_result = self.clear_vectors()

        # Get all memories that need embedding
        with self.transaction() as conn:
            memories = conn.execute("SELECT id, content FROM memories").fetchall()

        total = len(memories)
        embedded = 0
        errors = 0

        # Process in batches
        for i in range(0, total, batch_size):
            batch = memories[i : i + batch_size]
            memory_ids = [m[0] for m in batch]
            contents = [m[1] for m in batch]

            try:
                embeddings = self._embedding_engine.embed_batch(contents)

                with self.transaction() as conn:
                    for memory_id, embedding in zip(memory_ids, embeddings, strict=True):
                        # Delete any existing vector first (vec0 doesn't support INSERT OR REPLACE)
                        conn.execute("DELETE FROM memory_vectors WHERE rowid = ?", (memory_id,))
                        conn.execute(
                            "INSERT INTO memory_vectors (rowid, embedding) VALUES (?, ?)",
                            (memory_id, embedding.tobytes()),
                        )
                embedded += len(batch)
            except Exception as e:
                log.error("Failed to embed batch starting at {}: {}", i, e)
                errors += len(batch)

            if (i + batch_size) % 500 == 0 or i + batch_size >= total:
                log.info("Rebuild progress: {}/{} memories", min(i + batch_size, total), total)

        log.info(
            "Vector rebuild complete: {} embedded, {} errors out of {} total",
            embedded,
            errors,
            total,
        )

        return {
            "vectors_cleared": clear_result["vectors_cleared"],
            "memories_total": total,
            "memories_embedded": embedded,
            "memories_failed": errors,
            "new_dimension": clear_result["new_dimension"],
            "new_model": clear_result["new_model"],
        }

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
