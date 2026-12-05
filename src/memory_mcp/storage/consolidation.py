"""Memory consolidation (MemoryBank-inspired)."""

from __future__ import annotations

import json
import sqlite3

from memory_mcp.logging import get_logger
from memory_mcp.models import AuditOperation, ConsolidationCluster, MemoryType
from memory_mcp.storage.audit import _record_audit
from memory_mcp.storage.core import Database
from memory_mcp.storage.reader import _row_to_memory

log = get_logger("storage.consolidation")


# Keep independent provenance, learned histories and protected rows intact.
_ELIGIBLE = """
SELECT m.* FROM memories m
WHERE m.is_pinned=0 AND m.used_count=0 AND m.retrieved_count=0
AND NOT EXISTS (SELECT 1 FROM trust_history WHERE memory_id=m.id)
AND NOT EXISTS (SELECT 1 FROM retrieval_events WHERE memory_id=m.id)
AND NOT EXISTS (SELECT 1 FROM injection_log WHERE memory_id=m.id)
AND NOT EXISTS (SELECT 1 FROM memory_relationships WHERE from_memory_id=m.id OR to_memory_id=m.id)
AND NOT EXISTS (SELECT 1 FROM access_sequences WHERE from_memory_id=m.id OR to_memory_id=m.id)
"""


def _identity(row: sqlite3.Row) -> tuple:
    return tuple(
        row[key]
        for key in (
            "project_id",
            "memory_type",
            "content",
            "source",
            "session_id",
            "source_log_id",
            "category",
            "trust_score",
            "is_hot",
            "promotion_source",
            "extracted_at",
        )
    )


def find_consolidation_clusters(
    db: Database,
    memory_type: MemoryType | None = None,
    threshold: float | None = None,
    min_cluster_size: int | None = None,
) -> list[ConsolidationCluster]:
    """Plan exact merges only. Similarity alone cannot establish fact identity."""
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    minimum = max(2, min_cluster_size or db.settings.consolidation_min_cluster_size)
    groups: dict[tuple, list[sqlite3.Row]] = {}
    with db._connection() as conn:
        for row in conn.execute(_ELIGIBLE):
            if memory_type is None or row["memory_type"] == memory_type:
                groups.setdefault(_identity(row), []).append(row)

        clusters = []
        for identity, rows in groups.items():
            if len(rows) < minimum:
                continue
            ids = [r["id"] for r in rows]
            # Prefer the canonical key to keep future exact writes stable.
            rep = min(rows, key=lambda r: (len(r["content_hash"]), -r["access_count"], r["id"]))
            tags = {tag for r in rows for tag in _row_to_memory(db, r, conn).tags}
            clusters.append(
                ConsolidationCluster(
                    representative_id=rep["id"],
                    member_ids=ids,
                    avg_similarity=1.0,
                    total_access_count=sum(r["access_count"] for r in rows),
                    combined_tags=sorted(tags),
                    identity=identity,
                )
            )
        return clusters


def consolidate_cluster(db: Database, cluster: ConsolidationCluster) -> dict:
    """Recheck every member and its provenance under the write lock."""
    ids = set(cluster.member_ids)
    keep = cluster.representative_id
    if len(ids) < 2 or keep not in ids or cluster.identity is None:
        return {"success": False, "error": "Invalid consolidation plan"}
    deleted = sorted(ids - {keep})
    with db.transaction() as conn:
        rows = []
        for mid in sorted(ids):
            row = conn.execute(_ELIGIBLE + " AND m.id=?", (mid,)).fetchone()
            if row is None or _identity(row) != cluster.identity:
                return {"success": False, "error": "Consolidation plan is stale"}
            rows.append(row)
        tags = {r["id"]: set(_row_to_memory(db, r, conn).tags) for r in rows}
        added = sorted(set().union(*tags.values()) - tags[keep])
        conn.executemany("INSERT INTO memory_tags VALUES (?,?)", [(keep, t) for t in added])
        conn.execute(
            "UPDATE memories SET access_count=?, last_accessed_at=CURRENT_TIMESTAMP WHERE id=?",
            (sum(r["access_count"] for r in rows), keep),
        )
        for mid in deleted:
            conn.execute("DELETE FROM memory_vectors WHERE rowid=?", (mid,))
            conn.execute("DELETE FROM memories WHERE id=?", (mid,))
        _record_audit(
            db,
            conn,
            AuditOperation.CLEANUP_MEMORIES,
            target_type="consolidation",
            target_id=keep,
            details=json.dumps({"deleted_ids": deleted}),
        )
    return {
        "success": True,
        "representative_id": keep,
        "deleted_count": len(deleted),
        "deleted_ids": deleted,
        "tags_added": added,
    }


def preview_consolidation(
    db: Database,
    memory_type: MemoryType | None = None,
) -> dict:
    """Preview what consolidation would do without making changes.

    Args:
        memory_type: Optional filter by memory type

    Returns:
        Preview of consolidation results
    """
    clusters = find_consolidation_clusters(db, memory_type=memory_type)

    total_memories = sum(len(c.member_ids) for c in clusters)
    memories_to_delete = sum(len(c.member_ids) - 1 for c in clusters)

    pct = memories_to_delete / total_memories * 100 if total_memories > 0 else 0

    return {
        "cluster_count": len(clusters),
        "total_memories_in_clusters": total_memories,
        "memories_to_delete": memories_to_delete,
        "space_savings_pct": round(pct, 1),
        "clusters": [
            {
                "representative_id": c.representative_id,
                "member_count": len(c.member_ids),
                "avg_similarity": round(c.avg_similarity, 3),
                "total_access_count": c.total_access_count,
            }
            for c in clusters
        ],
    }


def run_consolidation(
    db: Database,
    memory_type: MemoryType | None = None,
    dry_run: bool = False,
) -> dict:
    """Run consolidation on all eligible clusters.

    Args:
        memory_type: Optional filter by memory type
        dry_run: If True, only preview without making changes

    Returns:
        Consolidation results
    """
    if dry_run:
        return preview_consolidation(db, memory_type=memory_type)

    clusters = find_consolidation_clusters(db, memory_type=memory_type)

    results: dict = {
        "clusters_processed": 0,
        "memories_deleted": 0,
        "errors": [],
    }

    for cluster in clusters:
        result = consolidate_cluster(db, cluster)
        if result.get("success"):
            results["clusters_processed"] += 1
            results["memories_deleted"] += result.get("deleted_count", 0)
        else:
            results["errors"].append(result.get("error"))

    log.info(
        "Consolidation complete: {} clusters, {} memories deleted",
        results["clusters_processed"],
        results["memories_deleted"],
    )

    return results
