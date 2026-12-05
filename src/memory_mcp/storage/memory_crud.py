"""Memory CRUD operations mixin for Storage class."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from memory_mcp.logging import get_logger
from memory_mcp.models import (
    AuditOperation,
    Memory,
    MemorySource,
    MemoryType,
    PromotionSource,
    RelationType,
)
from memory_mcp.redaction import redact_secrets
from memory_mcp.scope import Scope, memory_key
from memory_mcp.scoring import ensure_utc, utc_now

if TYPE_CHECKING:
    import numpy as np

log = get_logger("storage.memory_crud")


class Admission(NamedTuple):
    memory_id: int
    is_new: bool


class ValidationError(ValueError):
    """Raised when input validation fails."""


class MemoryCrudMixin:
    """Mixin providing memory CRUD methods for Storage."""

    def _validate_content(self, content: str, field_name: str = "content") -> None:
        """Validate content length against settings.

        Raises:
            ValidationError: If content is empty or exceeds max length.
        """
        if not content or not content.strip():
            raise ValidationError(f"{field_name} cannot be empty")
        if len(content) > self.settings.max_content_length:
            raise ValidationError(
                f"{field_name} too long: {len(content)} chars "
                f"(max: {self.settings.max_content_length})"
            )

    def _validate_tags(self, tags: list[str] | None) -> list[str]:
        """Validate and normalize tags.

        Returns:
            Normalized tag list (stripped, non-empty).

        Raises:
            ValidationError: If too many tags provided.
        """
        if not tags:
            return []
        # Strip whitespace and filter empty
        normalized = [t.strip() for t in tags if t and t.strip()]
        if len(normalized) > self.settings.max_tags:
            raise ValidationError(
                f"Too many tags: {len(normalized)} (max: {self.settings.max_tags})"
            )
        return normalized

    def _link_neighbors(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
        embedding: np.ndarray,
        project_id: str | None,
    ) -> None:
        """Similarity is evidence of a relationship, never of identity or contradiction."""
        thresholds = []
        if self.settings.auto_link_enabled:
            thresholds.append(self.settings.auto_link_threshold)
        if self.settings.semantic_dedup_enabled:
            thresholds.append(self.settings.semantic_dedup_threshold)
        if self.settings.auto_detect_contradictions:
            thresholds.append(self.settings.contradiction_threshold)
        if not thresholds or self.settings.auto_link_max < 1:
            return
        rows = conn.execute(
            """SELECT m.id, vec_distance_cosine(v.embedding, ?) AS distance
               FROM memory_vectors v JOIN memories m ON m.id=v.rowid
               WHERE m.project_id IS ? AND m.id != ?
               ORDER BY distance, m.id LIMIT ?""",
            (embedding.tobytes(), project_id, memory_id, self.settings.auto_link_max),
        )
        for row in rows:
            distance = row["distance"]
            if distance is not None and 1 - distance >= min(thresholds):
                conn.execute(
                    """INSERT OR IGNORE INTO memory_relationships
                       (from_memory_id, to_memory_id, relation_type) VALUES (?, ?, ?)""",
                    (memory_id, row["id"], RelationType.RELATES_TO.value),
                )

    @staticmethod
    def _repeat(conn: sqlite3.Connection, key: str, tags: list[str]) -> Admission | None:
        row = conn.execute(
            """UPDATE memories SET access_count=access_count+1,
               last_accessed_at=CURRENT_TIMESTAMP WHERE id=(
                 SELECT id FROM memories WHERE content_hash=? OR content_hash GLOB ?
                 ORDER BY id LIMIT 1
               ) RETURNING id""",
            (key, key + ":*"),
        ).fetchone()
        if row is None:
            return None
        conn.executemany(
            "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?, ?)",
            [(row[0], tag) for tag in tags],
        )
        return Admission(row[0], False)

    @cached_property
    def _classifier(self):
        from memory_mcp.ml_classification import get_classifier

        return get_classifier(self._embedding_engine)

    def classify_category(self, content: str, embedding: np.ndarray | None = None) -> str | None:
        from memory_mcp.categorization import infer_category

        if self.settings.ml_classification_enabled:
            vector = embedding if embedding is not None else self._embedding_engine.embed(content)
            category = self._classifier.classify(vector, self.settings.ml_classification_threshold)
            if category is not None:
                return category
        return infer_category(content)

    def recategorize(self, recategorize_all: bool, dry_run: bool) -> dict:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT id, content, content_hash, category FROM memories
                   WHERE ? OR category IS NULL""",
                (recategorize_all,),
            ).fetchall()
        changes = []
        for row in rows:
            new = self.classify_category(row["content"])
            if new != row["category"]:
                changes.append((row, new))
        if changes and not dry_run:
            with self.transaction() as conn:
                for row, new in changes:
                    updated = conn.execute(
                        """UPDATE memories SET category=?
                           WHERE id=? AND content_hash=? AND category IS ?""",
                        (new, row["id"], row["content_hash"], row["category"]),
                    )
                    if not updated.rowcount:
                        raise RuntimeError("Memory changed during recategorization. Retry.")
        return {
            "filter": "all" if recategorize_all else "uncategorized",
            "total_checked": len(rows),
            "unchanged": len(rows) - len(changes),
            "updated": 0 if dry_run else len(changes),
            "would_update": len(changes) if dry_run else 0,
            "dry_run": dry_run,
            "changes": [
                {
                    "id": row["id"],
                    "old": row["category"],
                    "new": new,
                    "preview": row["content"][:60].replace("\n", " "),
                }
                for row, new in changes[:20]
            ],
        }

    def store_memory(
        self,
        content: str,
        memory_type: MemoryType,
        source: MemorySource = MemorySource.MANUAL,
        tags: list[str] | None = None,
        is_hot: bool = False,
        source_log_id: int | None = None,
        session_id: str | None = None,
        project_id: str | None = None,
        category: str | None = None,
    ) -> Admission:
        """Store a new memory with embedding.

        Args:
            content: The memory content
            memory_type: Type of memory (project, pattern, etc.)
            source: How memory was created (manual, mined)
            tags: Optional tags for categorization
            is_hot: Whether to add to hot cache immediately
            source_log_id: Legacy provenance column, unused by current writers
            session_id: Conversation session ID for provenance tracking
            project_id: Project ID for project-aware filtering (e.g., "github/owner/repo")
            category: Subcategory within type (e.g., "decision", "architecture", "import")

        Returns:
            Tuple of (memory_id, is_new) where is_new indicates if a new
            memory was created (False means existing memory was updated).

        Raises:
            ValidationError: If content too long or too many tags.

        On duplicate content:
            - Increments access_count and updates last_accessed_at
            - Merges new tags with existing tags
            - Does NOT change memory_type or source (first write wins)
        """
        # Defense-in-depth validation
        self._validate_content(content)
        tags = self._validate_tags(tags)
        if self.settings.redact_secrets:
            content = redact_secrets(content)

        hash_val = memory_key(project_id, content)
        with self.transaction() as conn:
            repeat = self._repeat(conn, hash_val, tags)
            if repeat:
                return repeat

        # Trust score based on source type
        if source == MemorySource.MANUAL:
            trust_score = self.settings.trust_score_manual
        else:
            trust_score = self.settings.trust_score_mined

        # Compute importance score at admission time (MemGPT-inspired)
        importance_score = 0.5  # Default
        if self.settings.importance_scoring_enabled:
            from memory_mcp.scoring import compute_importance_score

            importance_score = compute_importance_score(
                content,
                self.settings.importance_length_weight,
                self.settings.importance_code_weight,
                self.settings.importance_entity_weight,
            )

        # Pre-compute embedding early - used for ML classification and semantic dedup
        # The embedding provider has caching, so this won't duplicate work
        embedding = self._embedding_engine.embed(content)

        if category is None:
            category = self.classify_category(content, embedding)

        with self.transaction() as conn:
            # Another writer may have admitted the same fact during inference.
            repeat = self._repeat(conn, hash_val, tags)
            if repeat:
                return repeat

            self._validate_vector_space(conn)
            extracted_at = utc_now().isoformat() if source == MemorySource.MINED else None
            cursor = conn.execute(
                """
                INSERT INTO memories (
                    content, content_hash, memory_type, source, is_hot,
                    trust_score, importance_score, source_log_id, extracted_at,
                    session_id, project_id, category
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id
                """,
                (
                    content,
                    hash_val,
                    memory_type.value,
                    source.value,
                    0,
                    trust_score,
                    importance_score,
                    source_log_id,
                    extracted_at,
                    session_id,
                    project_id,
                    category,
                ),
            )
            memory_id = cursor.fetchone()[0]

            # Update session memory count if session provided
            # Pass project_path so session gets proper context if created via upsert
            if session_id:
                self._update_session_activity(
                    conn, session_id, memory_delta=1, project_path=os.getcwd()
                )

            # Track project for project-aware features
            if project_id:
                self._track_project(conn, project_id)

            # Insert embedding only for new memories
            # Delete any orphaned vector entry first (vec0 doesn't support INSERT OR REPLACE)
            conn.execute("DELETE FROM memory_vectors WHERE rowid = ?", (memory_id,))
            conn.execute(
                "INSERT INTO memory_vectors (rowid, embedding) VALUES (?, ?)",
                (memory_id, embedding.tobytes()),
            )

            # Insert tags only for new memories
            if tags:
                conn.executemany(
                    "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?, ?)",
                    [(memory_id, tag) for tag in tags],
                )

            # Auto-link to related memories (builds knowledge graph automatically)
            if is_hot and not self.promote_to_hot(memory_id):
                raise ValidationError("Hot cache is full of pinned memories")
            self._link_neighbors(conn, memory_id, embedding, project_id)
            return Admission(memory_id, True)

    def _compute_hot_score(self, access_count: int, last_accessed_at: datetime | None) -> float:
        """Compute hot cache score for LRU ranking.

        Score = (access_count * access_weight) + (recency_boost * recency_weight)

        Recency boost uses exponential decay with configurable half-life.
        """
        access_weight = self.settings.hot_score_access_weight
        recency_weight = self.settings.hot_score_recency_weight
        halflife_days = self.settings.hot_score_recency_halflife_days

        # Access count component
        access_score = access_count * access_weight

        # Recency component with exponential decay
        recency_boost = 0.0
        if last_accessed_at:
            days_since_access = max(
                0.0, (utc_now() - ensure_utc(last_accessed_at)).total_seconds() / 86400
            )
            # Exponential decay: 1.0 at time 0, 0.5 at half-life, approaches 0
            recency_boost = 2 ** (-days_since_access / halflife_days) * recency_weight

        return access_score + recency_boost

    def _compute_salience_score(
        self,
        importance_score: float,
        trust_score: float,
        access_count: int,
        last_accessed_at: datetime | None,
    ) -> float:
        """Compute unified salience score for promotion/eviction decisions.

        Combines importance, trust, access frequency, and recency into a single
        metric (Engram-inspired). Used for smarter hot cache promotion than
        simple access count threshold.
        """
        from memory_mcp.scoring import compute_salience_score

        return compute_salience_score(
            importance_score=importance_score,
            trust_score=trust_score,
            access_count=access_count,
            last_accessed_at=last_accessed_at,
            importance_weight=self.settings.salience_importance_weight,
            trust_weight=self.settings.salience_trust_weight,
            access_weight=self.settings.salience_access_weight,
            recency_weight=self.settings.salience_recency_weight,
            recency_halflife_days=self.settings.salience_recency_halflife_days,
            max_access_count=self.settings.promoted_max_items,
        )

    @staticmethod
    def _tags(conn: sqlite3.Connection, ids: list[int]) -> dict[int, list[str]]:
        tags: dict[int, list[str]] = {mid: [] for mid in ids}
        if ids:
            rows = conn.execute(
                """SELECT memory_id,tag FROM memory_tags
                   WHERE memory_id IN (SELECT value FROM json_each(?)) ORDER BY tag""",
                (json.dumps(ids),),
            )
            for mid, tag in rows:
                tags[mid].append(tag)
        return tags

    def _rows_to_memories(self, rows: list[sqlite3.Row], conn: sqlite3.Connection) -> list[Memory]:
        tags = self._tags(conn, [r["id"] for r in rows])
        return [self._row_to_memory(r, conn, tags=tags[r["id"]]) for r in rows]

    def _row_to_memory(
        self,
        row: sqlite3.Row,
        conn: sqlite3.Connection,
        tags: list[str] | None = None,
        similarity: float | None = None,
    ) -> Memory:
        """Convert a database row to a Memory object. Must be called with lock held."""
        if tags is None:
            tags = [
                r["tag"]
                for r in conn.execute(
                    "SELECT tag FROM memory_tags WHERE memory_id = ?", (row["id"],)
                )
            ]

        last_accessed = row["last_accessed_at"]
        last_accessed_dt = datetime.fromisoformat(last_accessed) if last_accessed else None

        # Parse optional columns (may not exist before migrations)
        promo_source_str = row["promotion_source"]
        promotion_source = PromotionSource(promo_source_str) if promo_source_str else None

        is_pinned = bool(row["is_pinned"])
        trust_score_val = row["trust_score"]
        trust_score = trust_score_val if trust_score_val is not None else 1.0
        importance_score_val = row["importance_score"]
        importance_score = importance_score_val if importance_score_val is not None else 0.5
        source_log_id = row["source_log_id"]
        extracted_at_str = row["extracted_at"]
        extracted_at = datetime.fromisoformat(extracted_at_str) if extracted_at_str else None
        session_id = row["session_id"]
        project_id = row["project_id"]
        category = row["category"]

        # Helpfulness tracking (v16+)
        retrieved_count = row["retrieved_count"] or 0
        used_count = row["used_count"] or 0
        last_used_at_str = row["last_used_at"]
        last_used_at = datetime.fromisoformat(last_used_at_str) if last_used_at_str else None
        utility_score_val = row["utility_score"]
        utility_score = utility_score_val if utility_score_val is not None else 0.25

        hot_score = self._compute_hot_score(row["access_count"], last_accessed_dt)
        salience_score = self._compute_salience_score(
            importance_score, trust_score, row["access_count"], last_accessed_dt
        )

        return Memory(
            id=row["id"],
            content=row["content"],
            content_hash=row["content_hash"],
            memory_type=MemoryType(row["memory_type"]),
            source=MemorySource(row["source"]),
            is_hot=bool(row["is_hot"]),
            is_pinned=is_pinned,
            promotion_source=promotion_source,
            tags=tags,
            access_count=row["access_count"],
            last_accessed_at=last_accessed_dt,
            created_at=datetime.fromisoformat(row["created_at"]),
            trust_score=trust_score,
            importance_score=importance_score,
            source_log_id=source_log_id,
            extracted_at=extracted_at,
            session_id=session_id,
            project_id=project_id,
            category=category,
            retrieved_count=retrieved_count,
            exposure_count=row["exposure_count"],
            used_count=used_count,
            last_used_at=last_used_at,
            utility_score=utility_score,
            similarity=similarity,
            trust_score_decayed=self._compute_trust_decay(
                trust_score,
                datetime.fromisoformat(row["created_at"]),
                last_accessed_dt,
                MemoryType(row["memory_type"]),
                row["access_count"],
            ),
            hot_score=hot_score,
            salience_score=salience_score,
        )

    def get_memory(self, memory_id: int) -> Memory | None:
        """Get a memory by ID."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if not row:
                return None
            return self._row_to_memory(row, conn)

    def get_memory_by_hash(self, hash_val: str) -> Memory | None:
        """O(1) exact lookup by content hash."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id FROM memories WHERE content_hash = ?", (hash_val,)
            ).fetchone()
            if not row:
                return None
            # Re-fetch with full data using get_memory (RLock allows nested calls)
            return self.get_memory(row["id"])

    def get_memories_by_source_log(self, source_log_id: int) -> list[Memory]:
        """Get all memories that share a source_log_id.

        Args:
            source_log_id: The provenance id to match.

        Returns:
            List of Memory objects carrying that source_log_id.
        """
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE source_log_id = ? ORDER BY id",
                (source_log_id,),
            ).fetchall()
            return self._rows_to_memories(rows, conn)

    def update_memory(
        self,
        memory_id: int,
        content: str | None = None,
        tags: list[str] | None = None,
        category: str | None = None,
        memory_type: MemoryType | None = None,
    ) -> Memory | None:
        """Update an existing memory in place while preserving metadata and graph edges.

        Returns the updated Memory, or None if memory_id does not exist.
        Raises ValidationError if new content or tags fail validation.
        """
        existing = self.get_memory(memory_id)
        if existing is None:
            return None

        new_content = content
        new_embedding = None
        new_hash = None
        if new_content is not None:
            self._validate_content(new_content)
            if self.settings.redact_secrets:
                new_content = redact_secrets(new_content)
            new_hash = memory_key(existing.project_id, new_content)
            new_embedding = self._embedding_engine.embed(new_content)

        validated_tags = self._validate_tags(tags) if tags is not None else None

        with self.transaction() as conn:
            if new_hash is not None:
                conflict = conn.execute(
                    "SELECT id FROM memories "
                    "WHERE (content_hash = ? OR content_hash GLOB ?) AND id != ?",
                    (new_hash, new_hash + ":*", memory_id),
                ).fetchone()
                if conflict is not None:
                    raise ValidationError(f"Content duplicates existing memory #{conflict['id']}")

            updates: list[str] = []
            params: list = []

            if new_content is not None:
                updates.extend(["content = ?", "content_hash = ?"])
                params.extend([new_content, new_hash])
            if category is not None:
                updates.append("category = ?")
                params.append(category)
            if memory_type is not None:
                updates.append("memory_type = ?")
                params.append(memory_type.value)

            if updates:
                updates.append("last_accessed_at = CURRENT_TIMESTAMP")
                params.append(memory_id)
                conn.execute(
                    f"UPDATE memories SET {', '.join(updates)} WHERE id = ?",
                    params,
                )

            if new_embedding is not None:
                self._validate_vector_space(conn)
                conn.execute("DELETE FROM memory_vectors WHERE rowid = ?", (memory_id,))
                conn.execute(
                    "INSERT INTO memory_vectors (rowid, embedding) VALUES (?, ?)",
                    (memory_id, new_embedding.tobytes()),
                )

            if validated_tags is not None:
                conn.execute("DELETE FROM memory_tags WHERE memory_id = ?", (memory_id,))
                if validated_tags:
                    conn.executemany(
                        "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?, ?)",
                        [(memory_id, tag) for tag in validated_tags],
                    )

        return self.get_memory(memory_id)

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory."""
        # Capture content summary for audit before deletion
        memory = self.get_memory(memory_id)
        content_preview = memory.content[:100] if memory else None

        with self.transaction() as conn:
            conn.execute("DELETE FROM memory_vectors WHERE rowid = ?", (memory_id,))
            cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            deleted = cursor.rowcount > 0
            if deleted:
                self._record_audit(
                    conn,
                    AuditOperation.DELETE_MEMORY,
                    target_type="memory",
                    target_id=memory_id,
                    details=json.dumps({"content_preview": content_preview}),
                )
                log.info("Deleted memory id={}", memory_id)
            return deleted

    def update_access(self, memory_id: int) -> None:
        """Update access count and timestamp."""
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE memories
                SET access_count = access_count + 1,
                    last_accessed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (memory_id,),
            )

    def list_scope(
        self, project_id: str | None, memory_type: MemoryType | None, *, automatic: bool = False
    ) -> Scope:
        scope = (
            Scope.project(project_id, self.settings.project_include_global)
            if project_id or automatic
            else Scope()
        )
        return Scope(scope.owners, (memory_type,) if memory_type else ())

    def list_memories(
        self,
        memory_type: MemoryType | None = None,
        limit: int = 20,
        offset: int = 0,
        project_id: str | None = None,
        tag: str | None = None,
        category: str | None = None,
        *,
        automatic: bool = False,
    ) -> list[Memory]:
        """List memories with optional type, project, tag, and category filters."""
        with self._connection() as conn:
            scope = self.list_scope(project_id, memory_type, automatic=automatic)
            predicate, params = scope.sql(tag, category)
            rows = conn.execute(
                f"SELECT m.* FROM memories m WHERE {predicate} "
                "ORDER BY created_at DESC, m.id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()

            return self._rows_to_memories(rows, conn)

    def count_memories(
        self,
        memory_type: MemoryType | None = None,
        project_id: str | None = None,
        tag: str | None = None,
        category: str | None = None,
    ) -> int:
        """Use the same selection as the list query."""
        predicate, params = self.list_scope(project_id, memory_type).sql(tag, category)
        with self._connection() as conn:
            return conn.execute(
                f"SELECT COUNT(*) FROM memories m WHERE {predicate}", params
            ).fetchone()[0]

    def get_memory_history(self, days: int = 30) -> list[dict]:
        """Get daily memory creation counts for time-series charts."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    date(created_at) as day,
                    COUNT(*) as count,
                    SUM(CASE WHEN is_hot = 1 THEN 1 ELSE 0 END) as hot_count
                FROM memories
                WHERE created_at >= date('now', ?)
                GROUP BY date(created_at)
                ORDER BY day
                """,
                (f"-{days} days",),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_distinct_projects(self) -> list[str]:
        """Get sorted distinct project IDs and session paths."""
        with self._connection() as conn:
            memory_projects = conn.execute(
                """
                SELECT DISTINCT project_id
                FROM memories
                WHERE project_id IS NOT NULL AND project_id != ''
                """
            ).fetchall()
            session_projects = conn.execute(
                """
                SELECT DISTINCT project_path
                FROM sessions
                WHERE project_path IS NOT NULL AND project_path != ''
                """
            ).fetchall()
        projects = {row["project_id"] for row in memory_projects}
        projects.update(row["project_path"] for row in session_projects)
        return sorted(projects)

    def get_stats(self) -> dict:
        """Get memory statistics."""
        with self._connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            hot = conn.execute("SELECT COUNT(*) FROM memories WHERE is_hot = 1").fetchone()[0]
            by_type = {
                row["memory_type"]: row["count"]
                for row in conn.execute(
                    "SELECT memory_type, COUNT(*) as count FROM memories GROUP BY memory_type"
                )
            }
            by_source = {
                row["source"]: row["count"]
                for row in conn.execute(
                    "SELECT source, COUNT(*) as count FROM memories GROUP BY source"
                )
            }
            by_category = {
                (row["category"] or "uncategorized"): row["count"]
                for row in conn.execute(
                    "SELECT category, COUNT(*) as count FROM memories GROUP BY category"
                )
            }
            # Helpfulness aggregate stats
            helpfulness = conn.execute(
                """
                SELECT
                    SUM(retrieved_count) as total_retrieved,
                    SUM(used_count) as total_used,
                    AVG(trust_score) as avg_trust,
                    AVG(utility_score) as avg_utility
                FROM memories
                """
            ).fetchone()
            return {
                "total_memories": total,
                "hot_cache_count": hot,
                "by_type": by_type,
                "by_source": by_source,
                "by_category": by_category,
                "total_retrieved": helpfulness["total_retrieved"] or 0,
                "total_used": helpfulness["total_used"] or 0,
                "avg_trust": round(helpfulness["avg_trust"] or 0.7, 2),
                "avg_utility": round(helpfulness["avg_utility"] or 0.25, 2),
            }
