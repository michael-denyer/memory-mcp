"""Retrieval tracking mixin for Storage class (RAG-inspired)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from memory_mcp.embeddings import content_hash
from memory_mcp.logging import get_logger
from memory_mcp.models import Memory
from memory_mcp.scope import Scope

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
    ) -> list[int]:
        """Record which memories were retrieved for a query.

        Called after recall() to log which memories were returned.
        Enables tracking usage patterns for ranking feedback.

        Args:
            query: The recall query text
            memory_ids: IDs of memories returned
            similarities: Similarity scores for each memory

        Returns:
            List of retrieval event IDs
        """
        if not self.settings.retrieval_tracking_enabled:
            return []

        query_hash = content_hash(query)
        event_ids = []

        with self.transaction() as conn:
            for memory_id, similarity in zip(memory_ids, similarities):
                cursor = conn.execute(
                    """
                    INSERT INTO retrieval_events
                        (query_hash, memory_id, similarity, was_used, feedback)
                    VALUES (?, ?, ?, 0, NULL)
                    """,
                    (query_hash, memory_id, similarity),
                )
                event_ids.append(cursor.lastrowid)

                # Increment retrieved_count for utility score calculation
                conn.execute(
                    "UPDATE memories SET retrieved_count = retrieved_count + 1 WHERE id = ?",
                    (memory_id,),
                )

        log.debug(
            "Recorded {} retrieval events for query_hash={}",
            len(event_ids),
            query_hash[:8],
        )
        return event_ids

    def mark_retrieval_used(
        self,
        memory_id: int,
        query: str | None = None,
        feedback: str | None = None,
    ) -> int:
        """Mark a retrieved memory as actually used by the LLM.

        Called when user/system confirms a memory was helpful.
        If query is provided, marks the specific retrieval event.
        Otherwise, marks the most recent retrieval for this memory.

        Also updates denormalized counters on the memory:
        - Increments used_count
        - Sets last_used_at to current timestamp
        - Recomputes utility_score (Bayesian helpfulness)

        Args:
            memory_id: ID of the memory that was used
            query: Optional query to match specific retrieval
            feedback: Optional feedback (e.g., "helpful", "partially_helpful")

        Returns:
            Number of retrieval events updated (0 if tracking disabled, 1 if memory updated)
        """
        # Always update denormalized counters on the memory itself
        # even if retrieval_events tracking is disabled
        with self.transaction() as conn:
            # Update used_count and last_used_at on the memory
            conn.execute(
                """
                UPDATE memories
                SET used_count = used_count + 1,
                    last_used_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (memory_id,),
            )

            # Recompute Bayesian utility_score: (used + α) / (retrieved + α + β)
            # α=1 (prior successes), β=3 (assumes 25% base rate)
            conn.execute(
                """
                UPDATE memories
                SET utility_score = CAST(used_count + 1 AS REAL) / (retrieved_count + 4)
                WHERE id = ?
                """,
                (memory_id,),
            )

        if not self.settings.retrieval_tracking_enabled:
            log.debug("Marked memory {} as used", memory_id)
            return 1

        with self.transaction() as conn:
            if query:
                query_hash = content_hash(query)
                cursor = conn.execute(
                    """
                    UPDATE retrieval_events
                    SET was_used = 1, feedback = COALESCE(?, feedback)
                    WHERE memory_id = ? AND query_hash = ?
                    """,
                    (feedback, memory_id, query_hash),
                )
            else:
                # Mark most recent retrieval for this memory
                cursor = conn.execute(
                    """
                    UPDATE retrieval_events
                    SET was_used = 1, feedback = COALESCE(?, feedback)
                    WHERE id = (
                        SELECT id FROM retrieval_events
                        WHERE memory_id = ?
                        ORDER BY created_at DESC
                        LIMIT 1
                    )
                    """,
                    (feedback, memory_id),
                )

            updated = cursor.rowcount
            log.debug(
                "Marked memory {} as used ({} retrieval event(s))",
                memory_id,
                updated,
            )
            return max(1, updated)  # At least 1 for memory update

    def cleanup_old_retrieval_events(self, days: int = 90) -> int:
        """Remove old retrieval events to manage table size.

        Args:
            days: Delete events older than this many days

        Returns:
            Number of events deleted
        """
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()

        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM retrieval_events WHERE created_at < ?",
                (cutoff,),
            )
            deleted = cursor.rowcount
            if deleted > 0:
                log.info("Cleaned up {} old retrieval events (>{} days)", deleted, days)
            return deleted

    def get_recent_recalls(self, limit: int = 5, *, scope: Scope = Scope()) -> list[Memory]:
        """Return recently used memories within the requested visibility."""
        predicate, params = scope.sql()
        with self._connection() as conn:
            rows = conn.execute(
                f"""SELECT m.* FROM retrieval_events r JOIN memories m ON m.id = r.memory_id
                    WHERE r.was_used = 1 AND {predicate}
                    GROUP BY m.id ORDER BY MAX(r.created_at) DESC, MAX(r.id) DESC LIMIT ?""",
                (*params, limit),
            ).fetchall()
            return [self._row_to_memory(row, conn) for row in rows]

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
