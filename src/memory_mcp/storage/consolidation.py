"""Memory consolidation (MemoryBank-inspired) mixin for Storage class."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from memory_mcp.logging import get_logger
from memory_mcp.models import AuditOperation, ConsolidationCluster, MemoryType

if TYPE_CHECKING:
    pass

log = get_logger("storage.consolidation")


class ConsolidationMixin:
    """Mixin providing memory consolidation methods for Storage."""

    def find_consolidation_clusters(
        self,
        memory_type: MemoryType | None = None,
        threshold: float | None = None,
        min_cluster_size: int | None = None,
        project_id: str | None = None,
    ) -> list[ConsolidationCluster]:
        """Find clusters of similar memories that could be consolidated.

        Reads stored vectors from memory_vectors (falling back to embedding only
        when a vector is missing), computes cosine similarity via matrix multiply,
        never includes pinned memories in clusters, and never merges across
        distinct projects.
        """
        threshold = threshold or self.settings.consolidation_threshold
        min_size = min_cluster_size or self.settings.consolidation_min_cluster_size

        conditions = ["is_pinned = 0"]
        params: list = []
        if memory_type:
            conditions.append("memory_type = ?")
            params.append(memory_type.value)
        if project_id is not None:
            conditions.append("project_id = ?")
            params.append(project_id)

        where_clause = "WHERE " + " AND ".join(conditions)
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT id, content, access_count, is_hot, project_id
                FROM memories
                {where_clause}
                ORDER BY access_count DESC
                """,
                params,
            ).fetchall()

        if len(rows) < min_size:
            return []

        memory_ids = [r["id"] for r in rows]
        contents = {r["id"]: r["content"] for r in rows}
        access_counts = {r["id"]: r["access_count"] for r in rows}
        is_hot = {r["id"]: r["is_hot"] for r in rows}
        project_ids = {r["id"]: r["project_id"] for r in rows}

        # Reuse persisted vectors; embed only memories missing a stored vector
        stored_embeddings = self.get_embeddings_for_memories(memory_ids)
        missing_ids = [mid for mid in memory_ids if mid not in stored_embeddings]
        if missing_ids:
            computed = self._embedding_engine.embed_batch([contents[mid] for mid in missing_ids])
            for mid, emb in zip(missing_ids, computed, strict=True):
                stored_embeddings[mid] = emb

        import numpy as np

        matrix = np.vstack([stored_embeddings[mid] for mid in memory_ids]).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0, norms, 1.0)
        normed = matrix / safe_norms
        sim_matrix = normed @ normed.T

        clusters: list[ConsolidationCluster] = []
        assigned: set[int] = set()

        for i, mem_id in enumerate(memory_ids):
            if mem_id in assigned:
                continue

            cluster_members = [mem_id]
            similarities = []
            seed_project = project_ids[mem_id]

            for j, other_id in enumerate(memory_ids):
                if i == j or other_id in assigned:
                    continue
                if project_ids[other_id] != seed_project:
                    continue

                sim = float(sim_matrix[i, j])
                if sim >= threshold:
                    cluster_members.append(other_id)
                    similarities.append(sim)

            if len(cluster_members) >= min_size:
                all_tags: set[str] = set()
                for mid in cluster_members:
                    memory = self.get_memory(mid)
                    if memory:
                        all_tags.update(memory.tags)

                representative = max(
                    cluster_members,
                    key=lambda mid: (is_hot.get(mid, 0), access_counts.get(mid, 0)),
                )

                avg_sim = sum(similarities) / len(similarities) if similarities else 1.0
                clusters.append(
                    ConsolidationCluster(
                        representative_id=representative,
                        member_ids=cluster_members,
                        avg_similarity=avg_sim,
                        total_access_count=sum(access_counts.get(m, 0) for m in cluster_members),
                        combined_tags=sorted(all_tags),
                    )
                )

                assigned.update(cluster_members)

        log.info(
            "Found {} consolidation clusters from {} memories",
            len(clusters),
            len(memory_ids),
        )
        return clusters

    def consolidate_cluster(
        self,
        cluster: ConsolidationCluster,
    ) -> dict:
        """Consolidate a cluster by merging members into representative.

        Args:
            cluster: The cluster to consolidate

        Returns:
            Dict with consolidation results
        """
        if len(cluster.member_ids) < 2:
            return {"success": False, "error": "Cluster too small"}

        # Get representative memory
        representative = self.get_memory(cluster.representative_id)
        if not representative:
            return {"success": False, "error": "Representative memory not found"}

        deleted_ids = []
        new_tags: set[str] = set()

        with self.transaction() as conn:
            # Update representative with combined tags
            existing_tags = set(representative.tags)
            new_tags = set(cluster.combined_tags) - existing_tags

            for tag in new_tags:
                conn.execute(
                    "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?, ?)",
                    (cluster.representative_id, tag),
                )

            # Sum retrieved_count and used_count across merged members
            placeholders = ",".join("?" * len(cluster.member_ids))
            agg = conn.execute(
                f"""
                SELECT COALESCE(SUM(retrieved_count), 0) AS total_retrieved,
                       COALESCE(SUM(used_count), 0) AS total_used
                FROM memories
                WHERE id IN ({placeholders})
                """,
                cluster.member_ids,
            ).fetchone()
            total_retrieved = agg["total_retrieved"]
            total_used = agg["total_used"]
            new_utility = min(1.0, (total_used + 1) / (total_retrieved + 4))

            # Update representative with combined usage stats
            conn.execute(
                """
                UPDATE memories
                SET access_count = ?,
                    retrieved_count = ?,
                    used_count = ?,
                    utility_score = ?,
                    last_accessed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    cluster.total_access_count,
                    total_retrieved,
                    total_used,
                    new_utility,
                    cluster.representative_id,
                ),
            )

            # Repoint knowledge graph edges from merged members to representative
            # before deleting members (otherwise ON DELETE CASCADE drops them).
            non_rep_ids = [mid for mid in cluster.member_ids if mid != cluster.representative_id]
            for member_id in non_rep_ids:
                out_edges = conn.execute(
                    """
                    SELECT to_memory_id, relation_type
                    FROM memory_relationships
                    WHERE from_memory_id = ?
                    """,
                    (member_id,),
                ).fetchall()
                for edge in out_edges:
                    target_id = edge["to_memory_id"]
                    if target_id != cluster.representative_id and target_id not in non_rep_ids:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO memory_relationships
                                (from_memory_id, to_memory_id, relation_type)
                            VALUES (?, ?, ?)
                            """,
                            (cluster.representative_id, target_id, edge["relation_type"]),
                        )

                in_edges = conn.execute(
                    """
                    SELECT from_memory_id, relation_type
                    FROM memory_relationships
                    WHERE to_memory_id = ?
                    """,
                    (member_id,),
                ).fetchall()
                for edge in in_edges:
                    source_id = edge["from_memory_id"]
                    if source_id != cluster.representative_id and source_id not in non_rep_ids:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO memory_relationships
                                (from_memory_id, to_memory_id, relation_type)
                            VALUES (?, ?, ?)
                            """,
                            (source_id, cluster.representative_id, edge["relation_type"]),
                        )

            # Delete non-representative members
            for member_id in non_rep_ids:
                conn.execute(
                    "DELETE FROM memory_vectors WHERE rowid = ?",
                    (member_id,),
                )
                conn.execute(
                    "DELETE FROM memories WHERE id = ?",
                    (member_id,),
                )
                deleted_ids.append(member_id)

            # Record in audit log
            self._record_audit(
                conn,
                AuditOperation.CLEANUP_MEMORIES,
                target_type="consolidation",
                target_id=cluster.representative_id,
                details=json.dumps(
                    {
                        "merged_count": len(deleted_ids),
                        "deleted_ids": deleted_ids,
                        "avg_similarity": cluster.avg_similarity,
                    }
                ),
            )

        log.info(
            "Consolidated cluster: kept id={}, deleted {} members",
            cluster.representative_id,
            len(deleted_ids),
        )

        return {
            "success": True,
            "representative_id": cluster.representative_id,
            "deleted_count": len(deleted_ids),
            "deleted_ids": deleted_ids,
            "tags_added": list(new_tags),
        }

    def preview_consolidation(
        self,
        memory_type: MemoryType | None = None,
        project_id: str | None = None,
    ) -> dict:
        """Preview what consolidation would do without making changes."""
        clusters = self.find_consolidation_clusters(memory_type=memory_type, project_id=project_id)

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
        self,
        memory_type: MemoryType | None = None,
        dry_run: bool = False,
        project_id: str | None = None,
    ) -> dict:
        """Run consolidation on all eligible clusters."""
        if dry_run:
            return self.preview_consolidation(memory_type=memory_type, project_id=project_id)

        clusters = self.find_consolidation_clusters(memory_type=memory_type, project_id=project_id)

        results: dict = {
            "clusters_processed": 0,
            "memories_deleted": 0,
            "errors": [],
        }

        for cluster in clusters:
            result = self.consolidate_cluster(cluster)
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
