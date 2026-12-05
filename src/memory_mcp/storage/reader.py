"""Hydrate complete memories and evaluate their derived fields."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import TYPE_CHECKING

from memory_mcp.logging import get_logger
from memory_mcp.models import (
    Memory,
    MemorySource,
    MemoryType,
    PromotionSource,
)
from memory_mcp.scope import Scope
from memory_mcp.scoring import decayed_trust, ensure_utc, utc_now
from memory_mcp.storage.core import Database

if TYPE_CHECKING:
    pass

log = get_logger("storage.reader")


def _compute_hot_score(db: Database, access_count: int, last_accessed_at: datetime | None) -> float:
    """Compute hot cache score for LRU ranking.

    Score = (access_count * access_weight) + (recency_boost * recency_weight)

    Recency boost uses exponential decay with configurable half-life.
    """
    access_weight = db.settings.hot_score_access_weight
    recency_weight = db.settings.hot_score_recency_weight
    halflife_days = db.settings.hot_score_recency_halflife_days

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
    db: Database,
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
        importance_weight=db.settings.salience_importance_weight,
        trust_weight=db.settings.salience_trust_weight,
        access_weight=db.settings.salience_access_weight,
        recency_weight=db.settings.salience_recency_weight,
        recency_halflife_days=db.settings.salience_recency_halflife_days,
        max_access_count=db.settings.promoted_max_items,
    )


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


def _rows_to_memories(
    db: Database, rows: list[sqlite3.Row], conn: sqlite3.Connection
) -> list[Memory]:
    tags = _tags(conn, [r["id"] for r in rows])
    return [_row_to_memory(db, r, conn, tags=tags[r["id"]]) for r in rows]


def _row_to_memory(
    db: Database,
    row: sqlite3.Row,
    conn: sqlite3.Connection,
    tags: list[str] | None = None,
    similarity: float | None = None,
) -> Memory:
    """Convert a database row to a Memory object. Must be called with lock held."""
    if tags is None:
        tags = [
            r["tag"]
            for r in conn.execute("SELECT tag FROM memory_tags WHERE memory_id = ?", (row["id"],))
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

    hot_score = _compute_hot_score(db, row["access_count"], last_accessed_dt)
    salience_score = _compute_salience_score(
        db, importance_score, trust_score, row["access_count"], last_accessed_dt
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
        trust_score_decayed=_compute_trust_decay(
            db,
            trust_score,
            datetime.fromisoformat(row["created_at"]),
            last_accessed_dt,
            MemoryType(row["memory_type"]),
            row["access_count"],
        ),
        hot_score=hot_score,
        salience_score=salience_score,
    )


def get_memory(db: Database, memory_id: int) -> Memory | None:
    """Get a memory by ID."""
    with db._connection() as conn:
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row:
            return None
        return _row_to_memory(db, row, conn)


def get_memory_by_hash(db: Database, hash_val: str) -> Memory | None:
    """O(1) exact lookup by content hash."""
    with db._connection() as conn:
        row = conn.execute("SELECT id FROM memories WHERE content_hash = ?", (hash_val,)).fetchone()
        if not row:
            return None
        # Re-fetch with full data using get_memory (RLock allows nested calls)
        return get_memory(db, row["id"])


def get_memories_by_source_log(db: Database, source_log_id: int) -> list[Memory]:
    """Get all memories that share a source_log_id.

    Args:
        source_log_id: The provenance id to match.

    Returns:
        List of Memory objects carrying that source_log_id.
    """
    with db._connection() as conn:
        rows = conn.execute(
            "SELECT * FROM memories WHERE source_log_id = ? ORDER BY id",
            (source_log_id,),
        ).fetchall()
        return _rows_to_memories(db, rows, conn)


def list_scope(
    db: Database, project_id: str | None, memory_type: MemoryType | None, *, automatic: bool = False
) -> Scope:
    scope = (
        Scope.project(project_id, db.settings.project_include_global)
        if project_id or automatic
        else Scope()
    )
    return Scope(scope.owners, (memory_type,) if memory_type else ())


def list_memories(
    db: Database,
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
    with db._connection() as conn:
        scope = list_scope(db, project_id, memory_type, automatic=automatic)
        predicate, params = scope.sql(tag, category)
        rows = conn.execute(
            f"SELECT m.* FROM memories m WHERE {predicate} "
            "ORDER BY created_at DESC, m.id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()

        return _rows_to_memories(db, rows, conn)


def count_memories(
    db: Database,
    memory_type: MemoryType | None = None,
    project_id: str | None = None,
    tag: str | None = None,
    category: str | None = None,
) -> int:
    """Use the same selection as the list query."""
    predicate, params = list_scope(db, project_id, memory_type).sql(tag, category)
    with db._connection() as conn:
        return conn.execute(
            f"SELECT COUNT(*) FROM memories m WHERE {predicate}", params
        ).fetchone()[0]


def get_memory_history(db: Database, days: int = 30) -> list[dict]:
    """Get daily memory creation counts for time-series charts."""
    with db._connection() as conn:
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


def get_distinct_projects(db: Database) -> list[str]:
    """Get sorted distinct project IDs and session paths."""
    with db._connection() as conn:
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


def _get_trust_decay_halflife(db: Database, memory_type: MemoryType | None) -> float:
    """Get trust decay half-life for a specific memory type."""
    from memory_mcp.scoring import trust_halflife

    return trust_halflife(db.settings, memory_type)


def _compute_trust_decay(
    db: Database,
    base_trust: float,
    created_at: datetime,
    last_accessed_at: datetime | None = None,
    memory_type: MemoryType | None = None,
    access_count: int = 0,
) -> float:
    """Compute time-decayed trust score with usage-aware adjustment.

    Trust decays based on time since last meaningful interaction:
    - If recently accessed, decay is based on last_accessed_at (refresh on use)
    - Otherwise, decay is based on created_at
    - Decay rate varies by memory type (project decays slowest, conversation fastest)
    - Frequently-used memories decay slower (usage multiplier)

    This means memories that are actively used maintain their trust,
    while unused memories slowly decay - aligning with Engram's principle
    that frequently-used patterns should remain reliable.

    Args:
        base_trust: Initial trust (1.0 for manual, 0.7 for mined by default)
        created_at: When the memory was created
        last_accessed_at: When the memory was last accessed (optional)
        memory_type: Type of memory for per-type decay rate
        access_count: Number of times memory has been accessed (for usage-aware decay)

    Returns:
        Trust score with exponential decay applied based on staleness,
        adjusted for usage frequency.
    """
    return decayed_trust(
        base_trust,
        last_accessed_at or created_at,
        access_count,
        _get_trust_decay_halflife(db, memory_type),
    )
