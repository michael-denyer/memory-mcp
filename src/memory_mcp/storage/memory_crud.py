"""Memory CRUD operations."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import TYPE_CHECKING, NamedTuple

from memory_mcp.logging import get_logger
from memory_mcp.models import (
    AuditOperation,
    Memory,
    MemorySource,
    MemoryType,
    RelationType,
)
from memory_mcp.redaction import redact_secrets
from memory_mcp.scope import memory_key
from memory_mcp.scoring import utc_now
from memory_mcp.storage.audit import _record_audit
from memory_mcp.storage.core import Database
from memory_mcp.storage.hot_cache import promote_to_hot
from memory_mcp.storage.reader import get_memory
from memory_mcp.storage.sessions import _track_project, _update_session_activity

if TYPE_CHECKING:
    import numpy as np

log = get_logger("storage.memory_crud")


class Admission(NamedTuple):
    memory_id: int
    is_new: bool


class ValidationError(ValueError):
    """Raised when input validation fails."""


def _validate_content(db: Database, content: str, field_name: str = "content") -> None:
    """Validate content length against settings.

    Raises:
        ValidationError: If content is empty or exceeds max length.
    """
    if not content or not content.strip():
        raise ValidationError(f"{field_name} cannot be empty")
    if len(content) > db.settings.max_content_length:
        raise ValidationError(
            f"{field_name} too long: {len(content)} chars (max: {db.settings.max_content_length})"
        )


def _validate_tags(db: Database, tags: list[str] | None) -> list[str]:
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
    if len(normalized) > db.settings.max_tags:
        raise ValidationError(f"Too many tags: {len(normalized)} (max: {db.settings.max_tags})")
    return normalized


def _link_neighbors(
    db: Database,
    conn: sqlite3.Connection,
    memory_id: int,
    embedding: np.ndarray,
    project_id: str | None,
) -> None:
    """Similarity is evidence of a relationship, never of identity or contradiction."""
    thresholds = []
    if db.settings.auto_link_enabled:
        thresholds.append(db.settings.auto_link_threshold)
    if db.settings.semantic_dedup_enabled:
        thresholds.append(db.settings.semantic_dedup_threshold)
    if db.settings.auto_detect_contradictions:
        thresholds.append(db.settings.contradiction_threshold)
    if not thresholds or db.settings.auto_link_max < 1:
        return
    rows = conn.execute(
        """SELECT m.id, vec_distance_cosine(v.embedding, ?) AS distance
           FROM memory_vectors v JOIN memories m ON m.id=v.rowid
           WHERE m.project_id IS ? AND m.id != ?
           ORDER BY distance, m.id LIMIT ?""",
        (embedding.tobytes(), project_id, memory_id, db.settings.auto_link_max),
    )
    for row in rows:
        distance = row["distance"]
        if distance is not None and 1 - distance >= min(thresholds):
            conn.execute(
                """INSERT OR IGNORE INTO memory_relationships
                   (from_memory_id, to_memory_id, relation_type) VALUES (?, ?, ?)""",
                (memory_id, row["id"], RelationType.RELATES_TO.value),
            )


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


def classify_category(
    db: Database, content: str, embedding: np.ndarray | None = None
) -> str | None:
    from memory_mcp.categorization import infer_category

    if db.settings.ml_classification_enabled:
        vector = embedding if embedding is not None else db._embedding_engine.embed(content)
        category = db._classifier.classify(vector, db.settings.ml_classification_threshold)
        if category is not None:
            return category
    return infer_category(content)


def recategorize(db: Database, recategorize_all: bool, dry_run: bool) -> dict:
    with db._connection() as conn:
        rows = conn.execute(
            """SELECT id, content, content_hash, category FROM memories
               WHERE ? OR category IS NULL""",
            (recategorize_all,),
        ).fetchall()
    changes = []
    for row in rows:
        new = classify_category(db, row["content"])
        if new != row["category"]:
            changes.append((row, new))
    if changes and not dry_run:
        with db.transaction() as conn:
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
    db: Database,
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
    _validate_content(db, content)
    tags = _validate_tags(db, tags)
    if db.settings.redact_secrets:
        content = redact_secrets(content)

    hash_val = memory_key(project_id, content)
    with db.transaction() as conn:
        repeat = _repeat(conn, hash_val, tags)
        if repeat:
            return repeat

    # Trust score based on source type
    if source == MemorySource.MANUAL:
        trust_score = db.settings.trust_score_manual
    else:
        trust_score = db.settings.trust_score_mined

    # Compute importance score at admission time (MemGPT-inspired)
    importance_score = 0.5  # Default
    if db.settings.importance_scoring_enabled:
        from memory_mcp.scoring import compute_importance_score

        importance_score = compute_importance_score(
            content,
            db.settings.importance_length_weight,
            db.settings.importance_code_weight,
            db.settings.importance_entity_weight,
        )

    # Pre-compute embedding early - used for ML classification and semantic dedup
    # The embedding provider has caching, so this won't duplicate work
    embedding = db._embedding_engine.embed(content)

    if category is None:
        category = classify_category(db, content, embedding)

    with db.transaction() as conn:
        # Another writer may have admitted the same fact during inference.
        repeat = _repeat(conn, hash_val, tags)
        if repeat:
            return repeat

        db._validate_vector_space(conn)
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
            _update_session_activity(db, conn, session_id, memory_delta=1, project_path=os.getcwd())

        # Track project for project-aware features
        if project_id:
            _track_project(db, conn, project_id)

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
        if is_hot and not promote_to_hot(db, memory_id):
            raise ValidationError("Hot cache is full of pinned memories")
        _link_neighbors(db, conn, memory_id, embedding, project_id)
        return Admission(memory_id, True)


def update_memory(
    db: Database,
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
    existing = get_memory(db, memory_id)
    if existing is None:
        return None

    new_content = content
    new_embedding = None
    new_hash = None
    if new_content is not None:
        _validate_content(db, new_content)
        if db.settings.redact_secrets:
            new_content = redact_secrets(new_content)
        new_hash = memory_key(existing.project_id, new_content)
        new_embedding = db._embedding_engine.embed(new_content)

    validated_tags = _validate_tags(db, tags) if tags is not None else None

    with db.transaction() as conn:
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
            db._validate_vector_space(conn)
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

    return get_memory(db, memory_id)


def delete_memory(db: Database, memory_id: int) -> bool:
    """Delete a memory."""
    # Capture content summary for audit before deletion
    memory = get_memory(db, memory_id)
    content_preview = memory.content[:100] if memory else None

    with db.transaction() as conn:
        conn.execute("DELETE FROM memory_vectors WHERE rowid = ?", (memory_id,))
        cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        deleted = cursor.rowcount > 0
        if deleted:
            _record_audit(
                db,
                conn,
                AuditOperation.DELETE_MEMORY,
                target_type="memory",
                target_id=memory_id,
                details=json.dumps({"content_preview": content_preview}),
            )
            log.info("Deleted memory id={}", memory_id)
        return deleted


def update_access(db: Database, memory_id: int) -> None:
    """Update access count and timestamp."""
    with db.transaction() as conn:
        conn.execute(
            """
            UPDATE memories
            SET access_count = access_count + 1,
                last_accessed_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (memory_id,),
        )


def get_stats(db: Database) -> dict:
    """Get memory statistics."""
    with db._connection() as conn:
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
