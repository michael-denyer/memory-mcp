"""Vector search and recall mixin for Storage class."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime

from memory_mcp.logging import get_logger
from memory_mcp.models import (
    Memory,
    MemoryType,
    RecallMode,
    RecallModeConfig,
    RecallResult,
    RelationType,
    ScoreBreakdown,
    TrustReason,
)
from memory_mcp.scope import ALL_PROJECTS, Scope
from memory_mcp.scoring import (
    _compute_recency_score,
    compute_helpfulness_with_decay,
    compute_intent_boost,
    decayed_trust,
    infer_query_intent,
)

log = get_logger("storage.search")


@dataclass(frozen=True)
class RankedHit:
    row: sqlite3.Row
    similarity: float
    keyword: float
    intent: float
    recency: float
    trust: float
    scores: ScoreBreakdown

    @property
    def total(self) -> float:
        return self.scores.total + self.intent

    def attach(self, memory: Memory) -> Memory:
        return replace(
            memory,
            similarity=self.similarity,
            keyword_score=self.keyword or None,
            intent_boost=self.intent or None,
            recency_score=self.recency,
            trust_score_decayed=self.trust,
            composite_score=self.total,
            similarity_component=self.scores.similarity_component,
            recency_component=self.scores.recency_component,
            access_component=self.scores.access_component,
            trust_component=self.scores.trust_component,
            helpfulness_component=self.scores.helpfulness_component,
        )


class SearchMixin:
    """Mixin providing vector search and recall methods for Storage."""

    def get_recall_mode_config(self, mode: RecallMode) -> RecallModeConfig:
        """Get configuration for a recall mode preset."""
        if mode == RecallMode.PRECISION:
            return RecallModeConfig(
                threshold=self.settings.precision_threshold,
                limit=self.settings.precision_limit,
                similarity_weight=self.settings.precision_similarity_weight,
                recency_weight=self.settings.precision_recency_weight,
                access_weight=self.settings.precision_access_weight,
            )
        elif mode == RecallMode.EXPLORATORY:
            return RecallModeConfig(
                threshold=self.settings.exploratory_threshold,
                limit=self.settings.exploratory_limit,
                similarity_weight=self.settings.exploratory_similarity_weight,
                recency_weight=self.settings.exploratory_recency_weight,
                access_weight=self.settings.exploratory_access_weight,
            )
        else:  # BALANCED (default)
            return RecallModeConfig(
                threshold=self.settings.default_confidence_threshold,
                limit=self.settings.default_recall_limit,
                similarity_weight=self.settings.recall_similarity_weight,
                recency_weight=self.settings.recall_recency_weight,
                access_weight=self.settings.recall_access_weight,
            )

    def _compute_recency_score(
        self, created_at: datetime, last_accessed_at: datetime | None = None
    ) -> float:
        """Compute recency score (0-1) with exponential decay.

        Uses last_accessed_at when available, falling back to created_at.
        This ensures frequently-used memories maintain high recency scores,
        even if created long ago.

        Returns 1.0 for just-accessed/created items, decaying to 0.5 at half-life.
        """
        return _compute_recency_score(
            last_accessed_at or created_at, self.settings.recall_recency_halflife_days
        )[0]

    def _compute_trust_decay(
        self,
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
            self._get_trust_decay_halflife(memory_type),
        )

    def _compute_access_score(self, access_count: int, max_access: int) -> float:
        """Normalize access count to 0-1 range."""
        if max_access <= 0:
            return 0.0
        return min(1.0, access_count / max_access)

    def _get_fts_matches(
        self, query: str, conn: sqlite3.Connection, limit: int = 50, scope: Scope = ALL_PROJECTS
    ) -> dict[int, float]:
        """Get keyword matches from FTS5 with BM25 scores.

        Returns dict mapping memory_id to normalized keyword score (0-1).
        Used for hybrid search to boost semantically weak but keyword-relevant results.
        """
        # Check if FTS table exists
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_fts'"
        ).fetchone()
        if not table_exists:
            return {}

        # Escape FTS5 special characters and prepare query
        # Note: We use exact word matching (no * suffix) for precision
        # FTS5's Porter stemmer already handles word variations
        words = query.split()
        if not words:
            return {}

        # Build query with OR logic (any word match)
        # Escape double quotes in the query
        escaped_words = [w.replace('"', '""') for w in words if len(w) >= 2]
        if not escaped_words:
            return {}

        # Use OR matching - any keyword match is useful
        fts_query = " OR ".join(f'"{w}"' for w in escaped_words)

        try:
            predicate, params = scope.sql()
            rows = conn.execute(
                f"""
                SELECT memory_fts.rowid AS rowid, bm25(memory_fts) as score
                FROM memory_fts JOIN memories m ON m.id=memory_fts.rowid
                WHERE memory_fts MATCH ? AND {predicate}
                ORDER BY bm25(memory_fts)
                LIMIT ?
                """,
                (fts_query, *params, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            # FTS match failed (malformed query, etc)
            return {}

        if not rows:
            return {}

        # BM25 scores are negative (closer to 0 is better)
        # Normalize to 0-1 range (best match = 1.0)
        min_score = min(row["score"] for row in rows)
        max_score = max(row["score"] for row in rows)
        score_range = max_score - min_score if max_score != min_score else 1.0

        return {
            row["rowid"]: 1.0 - (row["score"] - min_score) / score_range if score_range else 1.0
            for row in rows
        }

    def _generate_recall_guidance(
        self,
        confidence: str,
        result_count: int,
        gated_count: int,
        mode: RecallMode,
    ) -> str:
        """Generate hallucination prevention guidance based on recall results.

        Provides explicit instructions on how to use (or not use) the results.
        """
        if confidence == "high" and result_count > 0:
            return (
                "HIGH CONFIDENCE: Use these memories directly. "
                "The top result closely matches your query."
            )
        elif confidence == "medium" and result_count > 0:
            return (
                "MEDIUM CONFIDENCE: Verify these memories apply to current context. "
                "Results are relevant but may need validation."
            )
        elif result_count == 0 and gated_count > 0:
            # Had results but all were below threshold
            return (
                f"NO CONFIDENT MATCH: {gated_count} memories were found but filtered "
                "due to low similarity. Reason from first principles or try a "
                "different query. Do NOT guess or hallucinate information."
            )
        elif result_count == 0:
            # No results at all
            suggestions = []
            if mode == RecallMode.PRECISION:
                suggestions.append("try 'exploratory' mode for broader search")
            suggestions.append("try rephrasing your query")
            suggestions.append("store relevant information with 'remember' first")

            return (
                "NO MATCH FOUND: No relevant memories exist for this query. "
                f"Suggestions: {'; '.join(suggestions)}. "
                "Do NOT fabricate or guess information."
            )
        else:
            # Low confidence with some results
            return (
                "LOW CONFIDENCE: Results have weak similarity to your query. "
                "Use with caution and verify independently. Consider that the "
                "information you need may not be stored yet."
            )

    def _compute_composite_score(
        self,
        similarity: float,
        recency_score: float,
        access_score: float,
        trust_score: float = 1.0,
        helpfulness_score: float = 0.25,
        weights: RecallModeConfig | None = None,
    ) -> ScoreBreakdown:
        """Compute weighted composite score for ranking.

        Combines semantic similarity with recency, access frequency, trust, and helpfulness.
        Trust and helpfulness weights are optional (default 0 and 0.05 respectively).

        Args:
            similarity: Semantic similarity score (0-1)
            recency_score: Time-decayed recency score (0-1)
            access_score: Normalized access count (0-1)
            trust_score: Trust score with decay (0-1)
            helpfulness_score: Bayesian utility_score (0-1), default 0.25 cold start
            weights: Optional custom weights from recall mode preset

        Returns:
            ScoreBreakdown with total and individual weighted components.
        """
        if weights:
            sim_weight = weights.similarity_weight
            rec_weight = weights.recency_weight
            acc_weight = weights.access_weight
        else:
            sim_weight = self.settings.recall_similarity_weight
            rec_weight = self.settings.recall_recency_weight
            acc_weight = self.settings.recall_access_weight

        trust_weight = self.settings.recall_trust_weight
        helpfulness_weight = self.settings.recall_helpfulness_weight

        sim_component = similarity * sim_weight
        rec_component = recency_score * rec_weight
        acc_component = access_score * acc_weight
        trust_component = trust_score * trust_weight
        helpfulness_component = helpfulness_score * helpfulness_weight

        return ScoreBreakdown(
            total=sim_component
            + rec_component
            + acc_component
            + trust_component
            + helpfulness_component,
            similarity_component=sim_component,
            recency_component=rec_component,
            access_component=acc_component,
            trust_component=trust_component,
            helpfulness_component=helpfulness_component,
        )

    def _rank_hit(
        self,
        row: sqlite3.Row,
        keyword: float,
        intent: dict[str, float],
        weights: RecallModeConfig,
        max_access: int,
        threshold: float,
    ) -> RankedHit | None:
        if row["distance"] is None:
            return None
        similarity = 1 - row["distance"]
        effective = similarity
        if keyword:
            boost_threshold = self.settings.hybrid_keyword_boost_threshold
            factor = 1 - similarity / boost_threshold if similarity < boost_threshold else 0.3
            weight = self.settings.hybrid_keyword_weight
            blended = similarity + weight * factor * (keyword - similarity)
            boost = weight * keyword if similarity < boost_threshold else 0
            effective = min(1.0, max(similarity + boost, similarity, blended))
        if effective < threshold:
            return None

        created = datetime.fromisoformat(row["created_at"])
        accessed = (
            datetime.fromisoformat(row["last_accessed_at"]) if row["last_accessed_at"] else None
        )
        used = datetime.fromisoformat(row["last_used_at"]) if row["last_used_at"] else None
        recency = self._compute_recency_score(created, accessed)
        trust = self._compute_trust_decay(
            row["trust_score"] if row["trust_score"] is not None else 1.0,
            created,
            accessed,
            MemoryType(row["memory_type"]),
            row["access_count"],
        )
        helpfulness = compute_helpfulness_with_decay(
            row["utility_score"] if row["utility_score"] is not None else 0.25,
            used,
            row["category"],
        )
        scores = self._compute_composite_score(
            effective,
            recency,
            self._compute_access_score(row["access_count"], max_access),
            trust,
            helpfulness,
            weights,
        )
        return RankedHit(
            row,
            similarity,
            keyword,
            compute_intent_boost(row["category"], intent),
            recency,
            trust,
            scores,
        )

    def _rank(
        self,
        conn: sqlite3.Connection,
        query: str,
        vector: bytes,
        scope: Scope,
        weights: RecallModeConfig,
        threshold: float,
        pool: int,
    ) -> tuple[list[RankedHit], int]:
        self._validate_vector_space(conn)
        predicate, params = scope.sql()
        rows = conn.execute(
            f"""SELECT m.*, vec_distance_cosine(v.embedding, ?) AS distance
                FROM memory_vectors v JOIN memories m ON m.id = v.rowid
                WHERE {predicate} ORDER BY distance,m.id LIMIT ?""",
            (vector, *params, pool),
        ).fetchall()
        keywords = (
            self._get_fts_matches(query, conn, pool, scope)
            if self.settings.hybrid_search_enabled
            else {}
        )
        missing = keywords.keys() - {row["id"] for row in rows}
        if missing:
            placeholders = ",".join("?" for _ in missing)
            rows.extend(
                conn.execute(
                    f"""SELECT m.*, vec_distance_cosine(v.embedding, ?) AS distance
                FROM memory_vectors v JOIN memories m ON m.id=v.rowid
                WHERE {predicate} AND m.id IN ({placeholders})""",
                    (vector, *params, *missing),
                )
            )
        intent = infer_query_intent(query)
        max_access = max((row["access_count"] for row in rows), default=1)
        hits = []
        for row in rows:
            hit = self._rank_hit(
                row, keywords.get(row["id"], 0.0), intent, weights, max_access, threshold
            )
            if hit is not None:
                hits.append(hit)
        hits.sort(key=lambda hit: hit.total, reverse=True)
        return hits, len(rows) - len(hits)

    def _hydrate(self, conn: sqlite3.Connection, hits: list[RankedHit]) -> list[Memory]:
        memories = self._rows_to_memories([hit.row for hit in hits], conn)
        return [hit.attach(memory) for hit, memory in zip(hits, memories, strict=True)]

    def search_page(
        self,
        query: str,
        scope: Scope,
        limit: int,
        offset: int = 0,
    ) -> tuple[list[Memory], int]:
        """Read-only ranked preview with a stable pool across pages."""
        vector = self._embedding_engine.embed(query).tobytes()
        weights = self.get_recall_mode_config(RecallMode.BALANCED)
        with self._connection() as conn:
            hits, _ = self._rank(conn, query, vector, scope, weights, weights.threshold, -1)
            return self._hydrate(conn, hits[offset : offset + limit]), len(hits)

    def recall(
        self,
        query: str,
        limit: int | None = None,
        threshold: float | None = None,
        mode: RecallMode | None = None,
        memory_types: list[MemoryType] | None = None,
        expand_relations: bool | None = None,
        project_id: str | None = None,
        read_only: bool = False,
        *,
        scope: Scope | None = None,
        session_id: str | None = None,
    ) -> RecallResult:
        """Rank scoped matches and deliver them as one storage operation."""
        effective_mode = mode or RecallMode.BALANCED
        weights = self.get_recall_mode_config(effective_mode)
        limit = weights.limit if limit is None else limit
        threshold = weights.threshold if threshold is None else threshold
        scope = scope or self.list_scope(project_id, None)
        if memory_types:
            scope = Scope(scope.owners, tuple(memory_types))
        expand = (
            self.settings.recall_expand_relations if expand_relations is None else expand_relations
        )
        vector = self._embedding_engine.embed(query).tobytes()
        with self._connection() if read_only else self.transaction() as conn:
            hits, gated = self._rank(conn, query, vector, scope, weights, threshold, limit * 3)
            direct = self._hydrate(conn, hits[:limit])
            memories = self.expand_via_relations(direct, scope=scope) if expand else direct
            if not read_only:
                self.record_retrieval_event(
                    query,
                    [m.id for m in memories],
                    [m.similarity or 0.0 for m in memories],
                    session_id=session_id,
                    project_id=project_id,
                )
                self._deliver(conn, direct, scope)
        confidence = "low"
        if direct:
            confidence = (
                "high"
                if direct[0].similarity > self.settings.high_confidence_threshold
                else "medium"
            )
        return RecallResult(
            memories=memories,
            confidence=confidence,
            gated_count=gated,
            mode=effective_mode,
            guidance=self._generate_recall_guidance(confidence, len(direct), gated, effective_mode),
        )

    def _deliver(self, conn: sqlite3.Connection, memories: list[Memory], scope: Scope) -> None:
        for memory in memories:
            conn.execute(
                """UPDATE memories SET access_count=access_count+1,
                       last_accessed_at=CURRENT_TIMESTAMP WHERE id=?""",
                (memory.id,),
            )
            if not memory.is_hot:
                self.check_auto_promote(memory.id)

        # Record access sequences for predictive cache (if enabled)
        if self.settings.predictive_cache_enabled and len(memories) >= 2:
            memory_ids = [m.id for m in memories]
            for i in range(len(memory_ids) - 1):
                self.record_access_sequence(memory_ids[i], memory_ids[i + 1])

        # Auto-warm hot cache with predicted next memories (based on top result)
        if self.settings.predictive_cache_enabled and memories:
            self.warm_predicted_cache(memories[0].id, scope=scope)

        # Auto-strengthen trust for high-similarity matches (confidence-weighted)
        if self.settings.trust_auto_strengthen_on_recall:
            for memory in memories:
                if (
                    memory.similarity
                    and memory.similarity >= self.settings.trust_high_similarity_threshold
                ):
                    # Confidence-weighted: similarity scales the boost
                    self.adjust_trust(
                        memory.id,
                        reason=TrustReason.HIGH_SIMILARITY_HIT,
                        delta=self.settings.trust_high_similarity_boost,
                        similarity=memory.similarity,
                    )

    def expand_via_relations(
        self,
        memories: list[Memory],
        max_per_memory: int | None = None,
        decay_factor: float | None = None,
        *,
        scope: Scope = ALL_PROJECTS,
    ) -> list[Memory]:
        """Expand recall results by traversing knowledge graph relations.

        For each memory, finds related memories via the knowledge graph and adds
        them with a decayed score. This implements Engram-style associative recall
        where one memory activates related memories.

        Relation handling:
        - relates_to, depends_on, elaborates: Add related memory
        - contradicts: Add with flag for user awareness
        - supersedes: Prefer the superseding (newer) memory

        Args:
            memories: Initial recall results to expand
            max_per_memory: Max related memories per source (default from config)
            decay_factor: Score decay for expanded results (default from config)

        Returns:
            Expanded list with related memories appended (deduplicated).
        """
        max_expansion = max_per_memory or self.settings.recall_max_expansion
        decay = decay_factor or self.settings.recall_expansion_decay

        # Track already-included memory IDs to avoid duplicates
        seen_ids = {m.id for m in memories}
        expanded: list[Memory] = []

        for source_memory in memories:
            # Get related memories (1-hop only)
            related = self.get_related(source_memory.id, direction="both")

            added_count = 0
            for related_memory, relation in related:
                if added_count >= max_expansion:
                    break
                if related_memory.id in seen_ids or not scope.contains(related_memory):
                    continue

                # Handle supersedes specially - if this memory supersedes another,
                # we already have the newer version, skip the old one
                if (
                    relation.relation_type == RelationType.SUPERSEDES
                    and relation.from_memory_id == source_memory.id
                ):
                    continue

                # Apply score decay from parent
                if source_memory.composite_score is not None:
                    related_memory.composite_score = source_memory.composite_score * decay
                if source_memory.similarity is not None:
                    related_memory.similarity = source_memory.similarity * decay

                expanded.append(related_memory)
                seen_ids.add(related_memory.id)
                added_count += 1

        return memories + expanded
