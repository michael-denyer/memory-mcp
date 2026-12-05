"""Memory CRUD operations mixin for Storage class."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime
from typing import TYPE_CHECKING

from memory_mcp.logging import get_logger
from memory_mcp.models import (
    AuditOperation,
    Memory,
    MemorySource,
    MemoryType,
    PromotionSource,
    RelationType,
    content_hash,
)
from memory_mcp.redaction import redact_secrets
from memory_mcp.scoring import ensure_utc, utc_now

if TYPE_CHECKING:
    import numpy as np

log = get_logger("storage.memory_crud")


_NEGATION_RE = re.compile(
    r"\b(?:not|never|don't|dont|doesn't|doesnt|cannot|can't|cant|avoid|disabled|"
    r"disable|deprecated|false|no longer|instead of|replaced|removed)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)*\b")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "have",
        "has",
        "are",
        "was",
        "were",
        "will",
        "can",
        "use",
        "uses",
        "using",
        "used",
        "all",
        "any",
        "only",
        "also",
        "but",
        "our",
        "its",
        "per",
    }
)


def _looks_like_contradiction(text_a: str, text_b: str) -> bool:
    """Return True when two high-similarity memories show a conflict signal.

    Distinguishes genuine contradictions from elaborations that merely add
    detail to an existing fact:
    - Negation/polarity asymmetry (one negates or forbids, the other doesn't)
    - Mutually differing numbers/versions (e.g. "PostgreSQL 14" vs "MySQL 8")
    - Symmetric term substitution (both sides introduce distinct non-stopword
      terms, rather than one side being a superset elaboration of the other)
    """
    neg_a = bool(_NEGATION_RE.search(text_a))
    neg_b = bool(_NEGATION_RE.search(text_b))
    if neg_a != neg_b:
        return True

    nums_a = set(_NUMBER_RE.findall(text_a))
    nums_b = set(_NUMBER_RE.findall(text_b))
    if nums_a and nums_b and nums_a != nums_b and not (nums_a <= nums_b or nums_b <= nums_a):
        return True

    tokens_a = {
        tok
        for raw in re.findall(r"[a-zA-Z0-9_./:-]{2,}", text_a.lower())
        if len(tok := raw.strip(".:-/")) >= 2 and tok not in _STOPWORDS
    }
    tokens_b = {
        tok
        for raw in re.findall(r"[a-zA-Z0-9_./:-]{2,}", text_b.lower())
        if len(tok := raw.strip(".:-/")) >= 2 and tok not in _STOPWORDS
    }
    only_a = tokens_a - tokens_b
    only_b = tokens_b - tokens_a
    # Pure elaboration (one side adds detail without replacing terms) is not a contradiction.
    if not only_a or not only_b:
        return False

    # Require symmetric substitution on a shared topic frame (at least 2 shared terms)
    # and a compact diff (typical of "uses X" vs "uses Y").
    shared = tokens_a & tokens_b
    return len(shared) >= 2 and len(only_a) <= 4 and len(only_b) <= 4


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

    def _find_semantic_duplicate(
        self,
        conn: sqlite3.Connection,
        embedding: np.ndarray,
        threshold: float,
        project_id: str | None = None,
    ) -> tuple[int, float] | None:
        """Find the most similar existing memory above threshold.

        Args:
            conn: Database connection
            embedding: Embedding of new content
            threshold: Minimum similarity to consider a duplicate
            project_id: Project ID for project-scoped dedup (None = global)

        Returns:
            Tuple of (memory_id, similarity) if found, None otherwise.
        """
        # Project-scoped dedup when project awareness is enabled
        if self.settings.project_awareness_enabled and project_id:
            row = conn.execute(
                """
                SELECT m.id, vec_distance_cosine(v.embedding, ?) as distance
                FROM memory_vectors v
                JOIN memories m ON m.id = v.rowid
                WHERE m.project_id = ?
                ORDER BY distance ASC
                LIMIT 1
                """,
                (embedding.tobytes(), project_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT m.id, vec_distance_cosine(v.embedding, ?) as distance
                FROM memory_vectors v
                JOIN memories m ON m.id = v.rowid
                ORDER BY distance ASC
                LIMIT 1
                """,
                (embedding.tobytes(),),
            ).fetchone()

        if row is None:
            return None

        similarity = 1 - row["distance"]
        if similarity >= threshold:
            return row["id"], similarity
        return None

    def _find_related_memories(
        self,
        conn: sqlite3.Connection,
        embedding: np.ndarray,
        memory_id: int,
        threshold: float,
        max_results: int,
        project_id: str | None = None,
    ) -> list[tuple[int, float]]:
        """Find semantically related memories for auto-linking.

        Args:
            conn: Database connection
            embedding: Embedding of the new memory
            memory_id: ID of the new memory (to exclude from results)
            threshold: Minimum similarity to consider related
            max_results: Maximum number of related memories to return
            project_id: Project ID for project-scoped search

        Returns:
            List of (memory_id, similarity) tuples, sorted by similarity desc.
        """
        # Project-scoped search when enabled
        if self.settings.project_awareness_enabled and project_id:
            rows = conn.execute(
                """
                SELECT m.id, vec_distance_cosine(v.embedding, ?) as distance
                FROM memory_vectors v
                JOIN memories m ON m.id = v.rowid
                WHERE m.id != ? AND m.project_id = ?
                ORDER BY distance ASC
                LIMIT ?
                """,
                (embedding.tobytes(), memory_id, project_id, max_results * 2),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT m.id, vec_distance_cosine(v.embedding, ?) as distance
                FROM memory_vectors v
                JOIN memories m ON m.id = v.rowid
                WHERE m.id != ?
                ORDER BY distance ASC
                LIMIT ?
                """,
                (embedding.tobytes(), memory_id, max_results * 2),
            ).fetchall()

        # Filter by threshold and limit
        results = []
        for row in rows:
            similarity = 1 - row["distance"]
            if similarity >= threshold:
                results.append((row["id"], similarity))
                if len(results) >= max_results:
                    break

        return results

    def _auto_link_related(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
        embedding: np.ndarray,
        project_id: str | None = None,
    ) -> int:
        """Auto-link a new memory to semantically related existing memories.

        Creates 'relates_to' relationships to similar memories. This builds
        the knowledge graph automatically without user intervention.

        Returns:
            Number of links created.
        """
        if not self.settings.auto_link_enabled:
            return 0

        related = self._find_related_memories(
            conn,
            embedding,
            memory_id,
            self.settings.auto_link_threshold,
            self.settings.auto_link_max,
            project_id,
        )

        links_created = 0
        for related_id, similarity in related:
            try:
                conn.execute(
                    """
                    INSERT INTO memory_relationships
                        (from_memory_id, to_memory_id, relation_type)
                    VALUES (?, ?, ?)
                    """,
                    (memory_id, related_id, RelationType.RELATES_TO.value),
                )
                links_created += 1
                log.debug(
                    "Auto-linked {} -> {} (similarity={:.2f})",
                    memory_id,
                    related_id,
                    similarity,
                )
            except sqlite3.IntegrityError:
                # Already linked
                pass

        if links_created > 0:
            log.info("Auto-linked memory {} to {} related memories", memory_id, links_created)

        return links_created

    def _compute_content_hash(self, content: str, project_id: str | None) -> str:
        """Compute project-scoped content hash when project awareness is enabled."""
        if self.settings.project_awareness_enabled and project_id:
            return content_hash(f"{project_id}:{content}")
        return content_hash(content)

    def _detect_contradictions(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
        content: str,
        embedding: np.ndarray,
        project_id: str | None = None,
    ) -> list[tuple[int, float]]:
        """Detect potential contradictions with existing memories.

        Finds very similar memories (same topic) and filters with a conflict
        heuristic so elaborations are not misclassified as contradictions.

        Returns:
            List of (memory_id, similarity) tuples for potential contradictions.
        """
        if not self.settings.auto_detect_contradictions:
            return []

        threshold = self.settings.contradiction_threshold
        raw_candidates = self._find_related_memories(
            conn, embedding, memory_id, threshold, max_results=5, project_id=project_id
        )
        if not raw_candidates:
            return []

        candidates: list[tuple[int, float]] = []
        for candidate_id, similarity in raw_candidates:
            row = conn.execute(
                "SELECT content FROM memories WHERE id = ?", (candidate_id,)
            ).fetchone()
            if row and _looks_like_contradiction(content, row["content"]):
                candidates.append((candidate_id, similarity))

        if candidates:
            log.info(
                "Detected {} potential contradiction(s) for memory {}",
                len(candidates),
                memory_id,
            )
            for candidate_id, similarity in candidates:
                try:
                    conn.execute(
                        """
                        INSERT INTO memory_relationships
                            (from_memory_id, to_memory_id, relation_type)
                        VALUES (?, ?, ?)
                        """,
                        (memory_id, candidate_id, RelationType.CONTRADICTS.value),
                    )
                    log.debug(
                        "Marked potential contradiction: {} <-> {} (similarity={:.2f})",
                        memory_id,
                        candidate_id,
                        similarity,
                    )
                except sqlite3.IntegrityError:
                    pass

        return candidates

    def _get_memory_by_id(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
    ) -> Memory | None:
        """Get a memory by ID using an existing connection."""
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_memory(row, conn)

    def _merge_with_existing(
        self,
        conn: sqlite3.Connection,
        new_content: str,
        existing: Memory,
        new_tags: list[str],
        similarity: float,
    ) -> tuple[int, bool]:
        """Merge new content with an existing similar memory.

        Strategy:
        - If new content is longer/richer: update content and embedding
        - Always merge tags
        - Increment access count

        Returns:
            Tuple of (memory_id, False) - False because not a new memory.
        """
        new_is_longer = len(new_content) > len(existing.content)

        if new_is_longer:
            # New content is richer - update content and embedding
            new_embedding = self._embedding_engine.embed(new_content)
            new_hash = self._compute_content_hash(new_content, existing.project_id)
            conn.execute(
                """
                UPDATE memories
                SET content = ?,
                    content_hash = ?,
                    access_count = access_count + 1,
                    last_accessed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (new_content, new_hash, existing.id),
            )
            conn.execute("DELETE FROM memory_vectors WHERE rowid = ?", (existing.id,))
            conn.execute(
                "INSERT INTO memory_vectors (rowid, embedding) VALUES (?, ?)",
                (existing.id, new_embedding.tobytes()),
            )
            log.info(
                "Merged memory #{}: updated content (similarity={:.2f}, {} -> {} chars)",
                existing.id,
                similarity,
                len(existing.content),
                len(new_content),
            )
        else:
            # Existing content is richer - just increment access
            conn.execute(
                """
                UPDATE memories
                SET access_count = access_count + 1,
                    last_accessed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (existing.id,),
            )
            log.info(
                "Merged memory #{}: kept existing content (similarity={:.2f})",
                existing.id,
                similarity,
            )

        # Merge tags
        if new_tags:
            conn.executemany(
                "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?, ?)",
                [(existing.id, tag) for tag in new_tags],
            )

        return existing.id, False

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
    ) -> tuple[int, bool]:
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

        hash_val = self._compute_content_hash(content, project_id)

        # Trust score based on source type
        if source == MemorySource.MANUAL:
            trust_score = self.settings.trust_score_manual
        else:
            trust_score = self.settings.trust_score_mined

        # Compute importance score at admission time (MemGPT-inspired)
        importance_score = 0.5  # Default
        if self.settings.importance_scoring_enabled:
            from memory_mcp.helpers import compute_importance_score

            importance_score = compute_importance_score(
                content,
                self.settings.importance_length_weight,
                self.settings.importance_code_weight,
                self.settings.importance_entity_weight,
            )

        # Pre-compute embedding early - used for ML classification and semantic dedup
        # The embedding provider has caching, so this won't duplicate work
        embedding = self._embedding_engine.embed(content)

        # Auto-infer category if not provided
        if category is None:
            if self.settings.ml_classification_enabled:
                # Hybrid ML + regex: uses embedding similarity to category prototypes
                from memory_mcp.ml_classification import hybrid_classify_category

                category = hybrid_classify_category(
                    content,
                    embedding=embedding,
                    provider=self._embedding_engine,
                    ml_threshold=self.settings.ml_classification_threshold,
                )
            else:
                # Pure regex-based classification
                from memory_mcp.helpers import infer_category

                category = infer_category(content)

            if category:
                log.debug("Auto-inferred category '{}' from content", category)

        with self.transaction() as conn:
            # Check if memory already exists (project-scoped when filtering enabled)
            if self.settings.project_awareness_enabled and project_id:
                # Project-scoped dedup: same content in different projects = different memories
                existing = conn.execute(
                    "SELECT id FROM memories WHERE content_hash = ? AND project_id = ?",
                    (hash_val, project_id),
                ).fetchone()
            else:
                # Global dedup: same content anywhere = same memory
                existing = conn.execute(
                    "SELECT id FROM memories WHERE content_hash = ?", (hash_val,)
                ).fetchone()

            if existing:
                # Update existing memory - merge tags, increment access
                memory_id = existing[0]
                conn.execute(
                    """
                    UPDATE memories
                    SET access_count = access_count + 1,
                        last_accessed_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (memory_id,),
                )

                # Merge new tags (INSERT OR IGNORE handles duplicates)
                if tags:
                    conn.executemany(
                        "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?, ?)",
                        [(memory_id, tag) for tag in tags],
                    )
                    log.debug(
                        "Updated existing memory id={} (merged {} tags)",
                        memory_id,
                        len(tags),
                    )
                else:
                    log.debug("Updated existing memory id={}", memory_id)

                return memory_id, False

            # Embedding already computed above for ML classification
            # Now use it for semantic deduplication
            if self.settings.semantic_dedup_enabled:
                similar = self._find_semantic_duplicate(
                    conn, embedding, self.settings.semantic_dedup_threshold, project_id
                )
                if similar:
                    existing_id, similarity = similar
                    existing_memory = self._get_memory_by_id(conn, existing_id)
                    if existing_memory:
                        return self._merge_with_existing(
                            conn, content, existing_memory, tags, similarity
                        )

            # No duplicate found - insert new memory
            extracted_at = (
                utc_now().strftime("%Y-%m-%d %H:%M:%S") if source == MemorySource.MINED else None
            )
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
                    int(is_hot),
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
            links_created = self._auto_link_related(conn, memory_id, embedding, project_id)

            # Detect potential contradictions
            contradictions = self._detect_contradictions(
                conn, memory_id, content, embedding, project_id
            )

            log.info(
                "Stored new memory id={} type={} trust={} project={} links={} contradictions={}",
                memory_id,
                memory_type.value,
                trust_score,
                project_id,
                links_created,
                len(contradictions),
            )

            return memory_id, True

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
        from memory_mcp.helpers import compute_salience_score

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

    def _get_row_value(self, row: sqlite3.Row, column: str, default=None):
        """Get column value from row, returning default if column doesn't exist."""
        return row[column] if column in set(row.keys()) else default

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
        promo_source_str = self._get_row_value(row, "promotion_source")
        promotion_source = PromotionSource(promo_source_str) if promo_source_str else None

        is_pinned = bool(self._get_row_value(row, "is_pinned", False))
        trust_score_val = self._get_row_value(row, "trust_score", 1.0)
        trust_score = trust_score_val if trust_score_val is not None else 1.0
        importance_score_val = self._get_row_value(row, "importance_score", 0.5)
        importance_score = importance_score_val if importance_score_val is not None else 0.5
        source_log_id = self._get_row_value(row, "source_log_id")
        extracted_at_str = self._get_row_value(row, "extracted_at")
        extracted_at = datetime.fromisoformat(extracted_at_str) if extracted_at_str else None
        session_id = self._get_row_value(row, "session_id")
        project_id = self._get_row_value(row, "project_id")
        category = self._get_row_value(row, "category")

        # Helpfulness tracking (v16+)
        retrieved_count = self._get_row_value(row, "retrieved_count", 0) or 0
        used_count = self._get_row_value(row, "used_count", 0) or 0
        last_used_at_str = self._get_row_value(row, "last_used_at")
        last_used_at = datetime.fromisoformat(last_used_at_str) if last_used_at_str else None
        utility_score_val = self._get_row_value(row, "utility_score", 0.25)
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
            used_count=used_count,
            last_used_at=last_used_at,
            utility_score=utility_score,
            similarity=similarity,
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
            return [self._row_to_memory(row, conn) for row in rows]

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
            new_hash = self._compute_content_hash(new_content, existing.project_id)
            new_embedding = self._embedding_engine.embed(new_content)

        validated_tags = self._validate_tags(tags) if tags is not None else None

        with self.transaction() as conn:
            if new_hash is not None:
                conflict = conn.execute(
                    "SELECT id FROM memories WHERE content_hash = ? AND id != ?",
                    (new_hash, memory_id),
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

    def list_memories(
        self,
        memory_type: MemoryType | None = None,
        limit: int = 20,
        offset: int = 0,
        project_id: str | None = None,
        tag: str | None = None,
        category: str | None = None,
    ) -> list[Memory]:
        """List memories with optional type, project, tag, and category filters."""
        with self._connection() as conn:
            conditions = []
            params: list = []
            joins = ""

            if memory_type:
                conditions.append("m.memory_type = ?")
                params.append(memory_type.value)

            if project_id:
                conditions.append("(m.project_id = ? OR m.project_id IS NULL)")
                params.append(project_id)

            if category:
                conditions.append("m.category = ?")
                params.append(category)

            if tag:
                joins = "JOIN memory_tags mt ON mt.memory_id = m.id"
                conditions.append("mt.tag = ?")
                params.append(tag)

            where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
            params.extend([limit, offset])

            rows = conn.execute(
                f"""
                SELECT m.* FROM memories m
                {joins}
                {where_clause}
                ORDER BY m.created_at DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()

            return [self._row_to_memory(row, conn) for row in rows]

    def count_memories(
        self,
        memory_type: MemoryType | None = None,
        project_id: str | None = None,
        tag: str | None = None,
        category: str | None = None,
    ) -> int:
        """Count memories matching optional filters."""
        with self._connection() as conn:
            conditions = []
            params: list = []
            joins = ""

            if memory_type:
                conditions.append("m.memory_type = ?")
                params.append(memory_type.value)

            if project_id:
                conditions.append("(m.project_id = ? OR m.project_id IS NULL)")
                params.append(project_id)

            if category:
                conditions.append("m.category = ?")
                params.append(category)

            if tag:
                joins = "JOIN memory_tags mt ON mt.memory_id = m.id"
                conditions.append("mt.tag = ?")
                params.append(tag)

            where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
            return conn.execute(
                f"SELECT COUNT(*) FROM memories m {joins} {where_clause}",
                params,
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
