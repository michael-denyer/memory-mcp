"""Retrieval tracking mixin for Storage class (RAG-inspired)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

from memory_mcp.logging import get_logger
from memory_mcp.models import Memory, content_hash
from memory_mcp.scope import ALL_PROJECTS, Scope
from memory_mcp.scoring import utc_now
from memory_mcp.storage.feedback import credit, expose

if TYPE_CHECKING:
    pass

log = get_logger("storage.retrieval")


class RetrievalMixin:
    """Mixin providing retrieval tracking methods for Storage."""

    def record_retrieval_event(
        self,
        query: str,
        memory_ids: list[int],
        similarities: list[float],
        *,
        session_id: str | None = None,
        project_id: str | None = None,
    ) -> list[int]:
        """Count each delivered hit once, independently of event-history retention."""
        batch = uuid4().hex
        query_hash = content_hash(query)
        events = []
        with self.transaction() as conn:
            for mid, similarity in zip(memory_ids, similarities, strict=True):
                changed = conn.execute(
                    "UPDATE memories SET retrieved_count=retrieved_count+1 WHERE id=?", (mid,)
                )
                if not changed.rowcount:
                    continue
                event = None
                if self.settings.retrieval_tracking_enabled:
                    event = conn.execute(
                        """INSERT INTO retrieval_events(query_hash,memory_id,similarity,was_used)
                           VALUES (?,?,?,0) RETURNING id""",
                        (query_hash, mid, similarity),
                    ).fetchone()[0]
                    events.append(event)
                exposure = expose(conn, mid, batch, "recall", session_id, project_id, event)
                if self.settings.retrieval_auto_mark_used:
                    credit(conn, exposure, "auto")
        return events

    def mark_retrieval_used(
        self,
        memory_id: int,
        query: str | None = None,
        feedback: str | None = None,
        *,
        session_id: str | None = None,
    ) -> int:
        """Credit the latest delivery, never walking back through older deliveries on retry."""
        digest = content_hash(query) if query else None
        with self.transaction() as conn:
            row = conn.execute(
                """SELECT i.id FROM injection_log i
                   LEFT JOIN retrieval_events e ON e.id=i.event_id
                   WHERE i.memory_id=? AND i.session_id IS ? AND i.batch_id IS NOT NULL
                     AND (? IS NULL OR e.query_hash=?) ORDER BY i.id DESC LIMIT 1""",
                (memory_id, session_id, digest, digest),
            ).fetchone()
            if row:
                return credit(conn, row[0], "explicit", feedback)
            if conn.execute(
                "SELECT 1 FROM injection_log WHERE memory_id=? LIMIT 1", (memory_id,)
            ).fetchone():
                return 0
            # Explicit feedback on a directly read record is itself an exposure.
            if (
                query
                or not conn.execute("SELECT 1 FROM memories WHERE id=?", (memory_id,)).fetchone()
            ):
                return 0
            exposure = expose(conn, memory_id, uuid4().hex, "explicit", session_id, None)
            return credit(conn, exposure, "explicit", feedback)

    def cleanup_old_retrieval_events(self, days: int = 90) -> int:
        """Remove old retrieval events to manage table size.

        Args:
            days: Delete events older than this many days

        Returns:
            Number of events deleted
        """
        cutoff = (utc_now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")

        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM retrieval_events WHERE created_at < ?",
                (cutoff,),
            )
            deleted = cursor.rowcount
            if deleted > 0:
                log.info("Cleaned up {} old retrieval events (>{} days)", deleted, days)
            return deleted

    def get_recent_recalls(
        self, limit: int = 5, project_id: str | None = None, *, scope: Scope = ALL_PROJECTS
    ) -> list[Memory]:
        """Return recently used memories within the requested visibility."""
        if project_id:
            scope = self.cache_scope(project_id)
        predicate, params = scope.sql()
        with self._connection() as conn:
            rows = conn.execute(
                f"""SELECT m.* FROM memories m WHERE m.last_used_at IS NOT NULL AND {predicate}
                    ORDER BY m.last_used_at DESC, m.id DESC LIMIT ?""",
                (*params, limit),
            ).fetchall()
            return self._rows_to_memories(rows, conn)

    def get_hot_cache(
        self, project_id: str | None = None, *, scope: Scope | None = None
    ) -> list[Memory]:
        """Combine recent uses, predictions and promoted items in priority order."""
        if not self.settings.hot_cache_enabled:
            return []
        scope = scope or self.cache_scope(project_id)
        limit = self.settings.hot_cache_max_items
        recent = self.get_recent_recalls(self.settings.hot_cache_recent_recalls_limit, scope=scope)

        def candidates():
            yield from recent
            for memory in recent[:3]:
                predictions = self.predict_next_memories(
                    memory.id, limit=self.settings.hot_cache_predictions_limit, scope=scope
                )
                yield from (p.memory for p in predictions)
            promoted = self.get_promoted_memories(scope=scope)
            yield from sorted(promoted, key=lambda m: m.salience_score or 0, reverse=True)

        selected: dict[int, Memory] = {}
        for memory in candidates():
            if scope.contains(memory):
                selected.setdefault(memory.id, memory)
            if len(selected) >= limit:
                break
        return list(selected.values())[:limit]
