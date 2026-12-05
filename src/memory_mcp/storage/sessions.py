"""Session (conversation provenance) mixin for Storage class."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import TYPE_CHECKING

from memory_mcp.logging import get_logger
from memory_mcp.models import Memory, MemoryType, PromotionSource, Session

if TYPE_CHECKING:
    pass

log = get_logger("storage.sessions")


class SessionsMixin:
    """Mixin providing session management methods for Storage."""

    def _update_session_activity(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        memory_delta: int = 0,
        log_delta: int = 0,
        project_path: str | None = None,
    ) -> None:
        """Update session activity counters. Creates session if needed.

        Args:
            conn: Database connection
            session_id: Session identifier
            memory_delta: Change in memory count (positive or negative)
            log_delta: Change in log count (positive or negative)
            project_path: Working directory for the session (used on insert,
                preserves existing value on update via COALESCE)
        """
        # Upsert: insert or update session
        # COALESCE preserves existing project_path if already set
        conn.execute(
            """
            INSERT INTO sessions (id, memory_count, log_count, project_path)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                last_activity_at = CURRENT_TIMESTAMP,
                memory_count = memory_count + excluded.memory_count,
                log_count = log_count + excluded.log_count,
                project_path = COALESCE(sessions.project_path, excluded.project_path)
            """,
            (session_id, memory_delta, log_delta, project_path),
        )

    def _track_project(
        self,
        conn: sqlite3.Connection,
        project_id: str,
        name: str | None = None,
        path: str | None = None,
    ) -> None:
        """Track a project for project awareness. Creates or updates last_accessed_at."""
        conn.execute(
            """
            INSERT INTO projects (id, name, path)
            VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                last_accessed_at = CURRENT_TIMESTAMP,
                name = COALESCE(excluded.name, projects.name),
                path = COALESCE(excluded.path, projects.path)
            """,
            (project_id, name, path),
        )

    def create_or_get_session(
        self,
        session_id: str,
        topic: str | None = None,
        project_path: str | None = None,
    ) -> Session:
        """Create a new session or return existing one.

        Args:
            session_id: Unique session identifier (UUID or transcript hash)
            topic: Optional topic description
            project_path: Working directory for the session

        Returns:
            Session object (created or existing)
        """
        with self.transaction() as conn:
            # Try to get existing
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()

            if row:
                return self._row_to_session(row)

            # Create new session
            conn.execute(
                """
                INSERT INTO sessions (id, topic, project_path)
                VALUES (?, ?, ?)
                """,
                (session_id, topic, project_path),
            )

            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            log.info("Created session id={} topic={}", session_id, topic)
            return self._row_to_session(row)

    def get_session(self, session_id: str) -> Session | None:
        """Get a session by ID."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return self._row_to_session(row) if row else None

    def list_sessions_summary(self, limit: int = 50) -> list[dict]:
        """List recent sessions with memory and hot-memory counts."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id as session_id,
                    s.project_path,
                    s.topic,
                    s.started_at as created_at,
                    s.last_activity_at as ended_at,
                    COUNT(m.id) as memory_count,
                    SUM(CASE WHEN m.is_hot = 1 THEN 1 ELSE 0 END) as hot_count
                FROM sessions s
                LEFT JOIN memories m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session_summary(self, session_id: str) -> dict | None:
        """Get dashboard summary dict for a single session."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT id as session_id, project_path, topic,
                       started_at as created_at, last_activity_at as ended_at
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_session_memory_rows(self, session_id: str) -> list[dict]:
        """Get raw memory dicts for a session ordered newest first."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT m.*
                FROM memories m
                WHERE m.session_id = ?
                ORDER BY m.created_at DESC
                """,
                (session_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session_memories(
        self,
        session_id: str,
        limit: int = 100,
    ) -> list[Memory]:
        """Get all memories from a specific session.

        Args:
            session_id: Session to get memories from
            limit: Maximum memories to return

        Returns:
            List of memories from the session, ordered by creation time
        """
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT m.*, GROUP_CONCAT(t.tag, ',') as tags_str
                FROM memories m
                LEFT JOIN memory_tags t ON m.id = t.memory_id
                WHERE m.session_id = ?
                GROUP BY m.id
                ORDER BY m.created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()

            memories = []
            for row in rows:
                tags_str = row["tags_str"]
                tags = tags_str.split(",") if tags_str else []
                memories.append(self._row_to_memory(row, conn, tags=tags))

            return memories

    def get_cross_session_patterns(self, min_sessions: int = 2) -> list[dict]:
        """Find memories injected across multiple sessions.

        The cross-session signal comes from injection history, not content
        similarity. A memory whose ``injection_log`` rows span at least
        ``min_sessions`` distinct sessions has proven useful in more than one
        conversation and is a candidate for hot-cache promotion.

        Content similarity cannot supply this signal here because
        ``memories.content_hash`` is UNIQUE, so no two memory rows ever share
        a hash and a GROUP BY content_hash can never span multiple sessions.

        Args:
            min_sessions: Minimum distinct sessions a memory must be injected in.

        Returns:
            List of dicts with memory info and cross-session injection counts.
        """
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    m.id,
                    m.content,
                    m.memory_type,
                    m.access_count,
                    m.is_hot,
                    COUNT(DISTINCT il.session_id) as session_count,
                    GROUP_CONCAT(DISTINCT il.session_id) as sessions
                FROM injection_log il
                JOIN memories m ON m.id = il.memory_id
                WHERE il.session_id IS NOT NULL
                GROUP BY il.memory_id
                HAVING COUNT(DISTINCT il.session_id) >= ?
                ORDER BY session_count DESC, m.access_count DESC
                LIMIT 50
                """,
                (min_sessions,),
            ).fetchall()

            return [
                {
                    "id": row["id"],
                    "content": row["content"][:200],  # Truncate for display
                    "memory_type": row["memory_type"],
                    "session_count": row["session_count"],
                    "total_accesses": row["access_count"],
                    "sessions": row["sessions"].split(",") if row["sessions"] else [],
                    "is_hot": bool(row["is_hot"]),
                }
                for row in rows
            ]

    def _row_to_session(self, row: sqlite3.Row) -> Session:
        """Convert a database row to a Session object."""
        return Session(
            id=row["id"],
            started_at=datetime.fromisoformat(row["started_at"]),
            last_activity_at=datetime.fromisoformat(row["last_activity_at"]),
            topic=row["topic"],
            project_path=row["project_path"],
            memory_count=row["memory_count"],
            log_count=row["log_count"],
        )

    # ========== Episodic Memory ==========

    def _compute_memory_salience(self, memory: Memory) -> float:
        """Compute and store salience score for a memory.

        Args:
            memory: Memory to compute salience for

        Returns:
            Computed salience score
        """
        salience = self._compute_salience_score(
            importance_score=memory.importance_score,
            trust_score=memory.trust_score,
            access_count=memory.access_count,
            last_accessed_at=memory.last_accessed_at,
        )
        memory.salience_score = salience
        return salience

    def end_session(
        self,
        session_id: str,
        promote_top: bool = True,
        promote_type: MemoryType = MemoryType.PROJECT,
    ) -> dict:
        """End a session and optionally promote top episodic memories.

        Mirrors human memory consolidation: episodic (short-term) memories
        that prove valuable get promoted to semantic (long-term) storage.

        Args:
            session_id: Session to end
            promote_top: Whether to promote top memories to long-term storage
            promote_type: Memory type for promoted memories (default: PROJECT)

        Returns:
            Dict with session summary and promotion results
        """
        session = self.get_session(session_id)
        if session is None:
            return {"success": False, "error": f"Session not found: {session_id}"}

        # Get and rank episodic memories by salience
        session_memories = self.get_session_memories(session_id)
        episodic_memories = [m for m in session_memories if m.memory_type == MemoryType.EPISODIC]

        for memory in episodic_memories:
            self._compute_memory_salience(memory)

        episodic_memories.sort(key=lambda m: m.salience_score or 0, reverse=True)

        # Promote top memories above threshold
        promoted_ids: list[int] = []
        if promote_top and episodic_memories:
            threshold = self.settings.episodic_promote_threshold
            candidates = [
                m
                for m in episodic_memories[: self.settings.episodic_promote_top_n]
                if (m.salience_score or 0) >= threshold
            ]

            if candidates:
                # Batch update memory types in single transaction
                with self.transaction() as conn:
                    for memory in candidates:
                        conn.execute(
                            "UPDATE memories SET memory_type = ? WHERE id = ?",
                            (promote_type.value, memory.id),
                        )
                        promoted_ids.append(memory.id)

                # Promote to hot cache after transaction commits
                for memory in candidates:
                    if not memory.is_hot:
                        self.promote_to_hot(memory.id, PromotionSource.SESSION_END)
                    log.info(
                        "Promoted episodic memory id={} to {} (salience={:.2f})",
                        memory.id,
                        promote_type.value,
                        memory.salience_score or 0,
                    )

        log.info(
            "Ended session {} with {} episodic memories, {} promoted",
            session_id[:8],
            len(episodic_memories),
            len(promoted_ids),
        )

        return {
            "success": True,
            "session_id": session_id,
            "episodic_count": len(episodic_memories),
            "promoted_count": len(promoted_ids),
            "promoted_ids": promoted_ids,
            "top_memories": [
                {
                    "id": m.id,
                    "content": m.content[:100],
                    "salience": round(m.salience_score or 0, 3),
                }
                for m in episodic_memories[:5]
            ],
        }
