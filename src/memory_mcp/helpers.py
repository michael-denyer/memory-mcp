"""Helper functions for MCP server tool implementations.

This module contains utility functions used by server.py tools for
validation, formatting, and response building.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from memory_mcp.categories import compute_helpfulness_with_decay as compute_helpfulness_with_decay
from memory_mcp.categories import compute_intent_boost as compute_intent_boost
from memory_mcp.categories import get_category_ttl as get_category_ttl
from memory_mcp.categories import get_demotion_multiplier as get_demotion_multiplier
from memory_mcp.categories import (
    get_promotion_salience_threshold as get_promotion_salience_threshold,
)
from memory_mcp.categories import get_temporal_scope as get_temporal_scope
from memory_mcp.categories import infer_category as infer_category
from memory_mcp.categories import infer_query_intent as infer_query_intent
from memory_mcp.categories import should_auto_pin as should_auto_pin
from memory_mcp.categories import should_promote_category as should_promote_category
from memory_mcp.logging import get_logger
from memory_mcp.models import DisplayCluster, Memory, MemoryType
from memory_mcp.responses import FormattedMemory, error_response
from memory_mcp.scoring import compute_importance_score as compute_importance_score
from memory_mcp.scoring import compute_salience_score as compute_salience_score
from memory_mcp.scoring import get_bayesian_helpfulness as get_bayesian_helpfulness
from memory_mcp.scoring import get_importance_breakdown as get_importance_breakdown
from memory_mcp.scoring import get_salience_breakdown as get_salience_breakdown

if TYPE_CHECKING:
    import numpy as np

log = get_logger("helpers")


def parse_memory_type(memory_type: str) -> MemoryType | None:
    """Parse memory type string, returning None if invalid."""
    try:
        return MemoryType(memory_type)
    except ValueError:
        return None


def invalid_memory_type_error() -> dict:
    """Return error for invalid memory type."""
    return error_response(f"Invalid memory_type. Use: {[t.value for t in MemoryType]}")


def format_age(created_at: datetime) -> str:
    """Format memory age as human-readable string."""
    now = datetime.now(timezone.utc)
    # Handle naive datetime (assume UTC) vs aware datetime
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    delta = now - created_at

    if delta.days >= 365:
        years = delta.days // 365
        return f"{years} year{'s' if years > 1 else ''}"
    elif delta.days >= 30:
        months = delta.days // 30
        return f"{months} month{'s' if months > 1 else ''}"
    elif delta.days >= 7:
        weeks = delta.days // 7
        return f"{weeks} week{'s' if weeks > 1 else ''}"
    elif delta.days >= 1:
        return f"{delta.days} day{'s' if delta.days > 1 else ''}"
    elif delta.seconds >= 3600:
        hours = delta.seconds // 3600
        return f"{hours} hour{'s' if hours > 1 else ''}"
    else:
        return "just now"


def get_similarity_confidence(
    similarity: float | None,
    high_threshold: float,
    default_threshold: float,
) -> str:
    """Map similarity score to confidence label.

    Args:
        similarity: Similarity score (0-1) or None
        high_threshold: Threshold for 'high' confidence
        default_threshold: Threshold for 'medium' confidence

    Returns:
        'high', 'medium', 'low', or 'unknown'
    """
    if similarity is None:
        return "unknown"
    if similarity >= high_threshold:
        return "high"
    if similarity >= default_threshold:
        return "medium"
    return "low"


def summarize_content(content: str, max_length: int = 150) -> str:
    """Create concise summary of memory content.

    - Strips code blocks to first line
    - Truncates long content with ellipsis
    - Preserves key information
    """
    lines = content.strip().split("\n")

    # If it's a code block, take the first meaningful line
    if content.startswith("```") or content.startswith("["):
        # Find first non-empty, non-fence line
        for line in lines:
            if line and not line.startswith("```") and not line.startswith("["):
                summary = line.strip()
                break
        else:
            summary = lines[0] if lines else content
    else:
        # Take first line for prose
        summary = lines[0].strip() if lines else content

    # Truncate if needed
    if len(summary) > max_length:
        summary = summary[: max_length - 3] + "..."

    return summary


def format_memories_for_llm(
    memories: list[Memory],
    high_threshold: float,
    default_threshold: float,
) -> tuple[list[FormattedMemory], str]:
    """Transform memories into LLM-friendly format.

    Args:
        memories: List of Memory objects to format
        high_threshold: Similarity threshold for 'high' confidence
        default_threshold: Similarity threshold for 'medium' confidence

    Returns:
        Tuple of (formatted memories list, context summary string)
    """
    if not memories:
        return [], "No matching memories found"

    formatted = []
    type_counts: dict[str, int] = {}

    for m in memories:
        # Count by type for summary
        mem_type = m.memory_type.value
        type_counts[mem_type] = type_counts.get(mem_type, 0) + 1

        formatted.append(
            FormattedMemory(
                summary=summarize_content(m.content),
                memory_type=mem_type,
                tags=m.tags[:5],  # Limit tags shown
                age=format_age(m.created_at),
                confidence=get_similarity_confidence(
                    m.similarity, high_threshold, default_threshold
                ),
                source_hint="hot cache" if m.is_hot else "cold storage",
            )
        )

    # Build context summary
    type_parts = [f"{count} {typ}" for typ, count in type_counts.items()]
    summary = f"Found {len(memories)} memories: {', '.join(type_parts)}"

    return formatted, summary


def get_promotion_suggestions(
    memories: list[Memory],
    promotion_threshold: int,
    max_suggestions: int = 2,
) -> list[dict]:
    """Generate promotion suggestions for frequently-accessed cold memories.

    Suggests promoting memories that:
    - Are NOT already in hot cache
    - Have high access count (>= promotion_threshold)
    - Were useful in this recall (high similarity)

    Args:
        memories: List of memories from recall
        promotion_threshold: Minimum access count to suggest promotion
        max_suggestions: Maximum number of suggestions to return

    Returns:
        List of dicts with memory_id, access_count, and reason.
    """
    suggestions = []

    for m in memories:
        if m.is_hot:
            continue  # Already hot, skip

        if m.access_count >= promotion_threshold:
            suggestions.append(
                {
                    "memory_id": m.id,
                    "access_count": m.access_count,
                    "reason": f"Accessed {m.access_count}x - consider promoting to hot cache",
                }
            )

        if len(suggestions) >= max_suggestions:
            break

    return suggestions


def build_ranking_factors(
    mode_name: str,
    similarity_weight: float,
    recency_weight: float,
    access_weight: float,
    trust_weight: float = 0.0,
    helpfulness_weight: float = 0.0,
    hybrid_enabled: bool = False,
    prefix: str = "",
) -> str:
    """Build ranking factors explanation string for recall responses.

    Args:
        mode_name: Name of the recall mode (e.g., 'balanced')
        similarity_weight: Weight for similarity factor (0-1)
        recency_weight: Weight for recency factor (0-1)
        access_weight: Weight for access factor (0-1)
        trust_weight: Weight for trust factor (0-1)
        helpfulness_weight: Weight for helpfulness factor (0-1)
        hybrid_enabled: Whether keyword boost is active
        prefix: Optional prefix to prepend

    Returns:
        Human-readable ranking factors string
    """
    factors = []

    # Only include factors with non-zero weight
    if similarity_weight > 0:
        factors.append(f"similarity ({int(similarity_weight * 100)}%)")
    if recency_weight > 0:
        factors.append(f"recency ({int(recency_weight * 100)}%)")
    if access_weight > 0:
        factors.append(f"access ({int(access_weight * 100)}%)")
    if trust_weight > 0:
        factors.append(f"trust ({int(trust_weight * 100)}%)")
    if helpfulness_weight > 0:
        factors.append(f"helpfulness ({int(helpfulness_weight * 100)}%)")

    base = f"Mode: {mode_name} | Ranked by: " + " + ".join(factors)

    if hybrid_enabled:
        base += " [keyword boost active]"

    return f"{prefix} | {base}" if prefix else base


# ========== Semantic Clustering for Display (RePo-inspired) ==========


def _generate_cluster_label(memories: list[Memory], max_words: int = 4) -> str:
    """Generate a human-readable label from cluster contents.

    Strategy:
    1. Find common tags across members
    2. Use most common tag as label
    3. Fall back to memory type if no tags

    Args:
        memories: Memories in the cluster
        max_words: Maximum words in the label

    Returns:
        Human-readable label (e.g., "Python Development", "Testing")
    """
    # Collect all tags and count frequency
    tag_counts: Counter[str] = Counter()
    for m in memories:
        for tag in m.tags:
            tag_counts[tag] += 1

    if tag_counts:
        # Use most common tag, title-cased
        most_common = tag_counts.most_common(1)[0][0]
        # Title-case and limit words
        words = most_common.replace("-", " ").replace("_", " ").split()
        label = " ".join(w.capitalize() for w in words[:max_words])
        return label

    # Fall back to memory type
    type_counts: Counter[str] = Counter(m.memory_type.value for m in memories)
    most_common_type = type_counts.most_common(1)[0][0]
    return most_common_type.capitalize()


def _compute_pairwise_similarity(emb_a: "np.ndarray", emb_b: "np.ndarray") -> float:
    """Compute cosine similarity between two embeddings.

    Args:
        emb_a: First embedding vector (assumed normalized or will normalize)
        emb_b: Second embedding vector

    Returns:
        Cosine similarity (0-1)
    """
    import numpy as np

    norm_a = np.linalg.norm(emb_a)
    norm_b = np.linalg.norm(emb_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(emb_a, emb_b) / (norm_a * norm_b))


def cluster_memories_for_display(
    memories: list[Memory],
    embeddings: dict[int, "np.ndarray"],
    threshold: float = 0.70,
    min_cluster_size: int = 2,
    max_clusters: int = 5,
) -> tuple[list[DisplayCluster], list[Memory]]:
    """Cluster memories semantically for display.

    Uses greedy clustering to group similar memories together,
    reducing cognitive load (RePo research-inspired).

    Algorithm:
    1. Start with first memory as cluster seed
    2. For each subsequent memory, check similarity to existing cluster centers
    3. If similarity >= threshold, add to that cluster
    4. Otherwise, start new cluster (up to max_clusters)
    5. Remaining items go to unclustered list

    Args:
        memories: Memories to cluster (should be pre-sorted by score)
        embeddings: Dict mapping memory_id to embedding vector
        threshold: Similarity threshold for grouping (default 0.70)
        min_cluster_size: Minimum items to form a named cluster
        max_clusters: Maximum clusters before remaining go to 'Other'

    Returns:
        Tuple of (clusters, unclustered) where:
        - clusters: List of DisplayCluster objects with label, members, similarity
        - unclustered: List of memories not in any cluster
    """
    if not memories or not embeddings:
        return [], list(memories)

    # Build cluster assignments
    # Each cluster is: [seed_memory_id, [member_memories], [similarities]]
    clusters_raw: list[tuple[int, list[Memory], list[float]]] = []
    unclustered: list[Memory] = []

    for memory in memories:
        if memory.id not in embeddings:
            unclustered.append(memory)
            continue

        mem_embedding = embeddings[memory.id]
        best_cluster_idx = -1
        best_similarity = 0.0

        # Find best matching cluster
        for i, (seed_id, members, _) in enumerate(clusters_raw):
            if seed_id not in embeddings:
                continue
            seed_embedding = embeddings[seed_id]
            sim = _compute_pairwise_similarity(mem_embedding, seed_embedding)
            if sim >= threshold and sim > best_similarity:
                best_cluster_idx = i
                best_similarity = sim

        if best_cluster_idx >= 0:
            # Add to existing cluster
            clusters_raw[best_cluster_idx][1].append(memory)
            clusters_raw[best_cluster_idx][2].append(best_similarity)
        elif len(clusters_raw) < max_clusters:
            # Start new cluster
            clusters_raw.append((memory.id, [memory], [1.0]))
        else:
            # Max clusters reached, add to unclustered
            unclustered.append(memory)

    # Convert to DisplayCluster objects
    clusters: list[DisplayCluster] = []
    for seed_id, members, similarities in clusters_raw:
        if len(members) < min_cluster_size:
            # Too small, move to unclustered
            unclustered.extend(members)
        else:
            avg_sim = sum(similarities) / len(similarities) if similarities else 0.0
            label = _generate_cluster_label(members)
            clusters.append(
                DisplayCluster(
                    label=label,
                    members=members,  # Already sorted by original order (score)
                    avg_similarity=round(avg_sim, 3),
                )
            )

    return clusters, unclustered


# ========== Concise Memory Formatting ==========

# Category display prefixes (uppercase for visibility)
_CATEGORY_PREFIXES: dict[str, str] = {
    "antipattern": "ANTIPATTERN",
    "landmine": "WARNING",
    "decision": "DECISION",
    "convention": "CONVENTION",
    "preference": "PREFERENCE",
    "lesson": "LESSON",
    "constraint": "CONSTRAINT",
    "architecture": "ARCHITECTURE",
    "context": "CONTEXT",
    "bug": "BUG",
    "todo": "TODO",
    "workflow": "WORKFLOW",
    "snippet": "SNIPPET",
    "reference": "REFERENCE",
    "observation": "OBSERVATION",
    "command": "COMMAND",
}


def _get_category_prefix(memory: Memory) -> str:
    """Get display prefix for memory category.

    Args:
        memory: Memory to get prefix for

    Returns:
        Category prefix (e.g., "CONSTRAINT") or empty string
    """
    if memory.category:
        return _CATEGORY_PREFIXES.get(memory.category, memory.category.upper())
    return ""


def _compute_decayed_trust(memory: Memory) -> float:
    if memory.trust_score_decayed is not None:
        return memory.trust_score_decayed
    from memory_mcp.config import get_settings
    from memory_mcp.scoring import decayed_trust, trust_halflife

    return decayed_trust(
        memory.trust_score,
        memory.last_accessed_at or memory.created_at,
        memory.access_count,
        trust_halflife(get_settings(), memory.memory_type),
    )


def _get_confidence_label(memory: Memory) -> str:
    """Get confidence label for memory.

    Uses decayed trust score to account for staleness.
    Stale memories with high raw trust will show lower confidence
    to signal that they may need re-verification.

    Args:
        memory: Memory to get confidence for

    Returns:
        'high', 'medium', or 'low'
    """
    decayed_trust = _compute_decayed_trust(memory)
    if decayed_trust >= 0.8:
        return "high"
    elif decayed_trust >= 0.5:
        return "medium"
    return "low"


def _get_source_label(memory: Memory) -> str | None:
    """Get source label for memory.

    Args:
        memory: Memory to get source for

    Returns:
        Source label or None
    """
    if memory.source.value == "mined":
        return "mined"
    # Check tags for bootstrap source
    if memory.tags:
        for tag in memory.tags:
            if tag == "auto-bootstrap":
                return "bootstrap"
            if tag.endswith(".md"):
                return tag
    return None


def _format_verified_date(memory: Memory) -> str | None:
    """Format last verified date (last_accessed_at) as YYYY-MM-DD.

    Args:
        memory: Memory to format date for

    Returns:
        Formatted date or None
    """
    if memory.last_accessed_at:
        return memory.last_accessed_at.strftime("%Y-%m-%d")
    return None


def _get_staleness_indicator(memory: Memory) -> str | None:
    """Get staleness indicator for memory.

    Shows a warning when memory hasn't been verified recently,
    signaling to the LLM that the information may need re-verification.

    Args:
        memory: Memory to check staleness for

    Returns:
        Staleness warning string or None if fresh
    """
    from datetime import datetime

    # If never verified (no last_used_at), warn about it
    if not memory.last_used_at:
        return "never verified"

    days_since_use = (datetime.now() - memory.last_used_at).days

    # Stale thresholds by memory type
    # Transient types stale faster, durable types stale slower
    from memory_mcp.storage import MemoryType

    type_stale_thresholds = {
        MemoryType.EPISODIC: 3,
        MemoryType.CONVERSATION: 7,
        MemoryType.PATTERN: 14,
        MemoryType.PROJECT: 21,
        MemoryType.REFERENCE: 30,
    }
    default_threshold = 14

    threshold = type_stale_thresholds.get(memory.memory_type, default_threshold)

    if days_since_use >= threshold:
        return f"stale {days_since_use}d"

    return None


def format_memory_concise(
    memory: Memory,
    max_chars: int = 200,
    include_metadata: bool = True,
) -> str:
    """Format a memory in concise format for hot cache injection.

    Format:
    - CATEGORY: content [id:N, confidence: X, source: Y, verified: Z]

    Args:
        memory: Memory to format
        max_chars: Maximum characters for content
        include_metadata: Whether to include metadata brackets

    Returns:
        Formatted memory string
    """
    # Get category prefix
    prefix = _get_category_prefix(memory)

    # Truncate content
    content = memory.content
    if len(content) > max_chars:
        content = content[:max_chars] + "..."

    # Build metadata parts
    metadata_parts = [f"id:{memory.id}"]

    if include_metadata:
        # Confidence (uses decayed trust)
        confidence = _get_confidence_label(memory)
        metadata_parts.append(f"confidence: {confidence}")

        # Staleness warning (optional - only if stale)
        staleness = _get_staleness_indicator(memory)
        if staleness:
            metadata_parts.append(staleness)

        # Source (optional)
        source = _get_source_label(memory)
        if source:
            metadata_parts.append(f"source: {source}")

        # Verified date (optional)
        verified = _format_verified_date(memory)
        if verified:
            metadata_parts.append(f"verified: {verified}")

    metadata = ", ".join(metadata_parts)

    # Build final string
    if prefix:
        return f"- {prefix}: {content} [{metadata}]"
    return f"- {content} [{metadata}]"


def format_hot_cache_concise(
    memories: list[Memory],
    project_id: str | None = None,
    max_chars: int = 200,
) -> str:
    """Format hot cache memories in concise format.

    Format:
    [MEMORY: Hot Cache (repo: X, N items)]
    - CONSTRAINT: Use pnpm, never npm. [id:42, confidence: high, verified: 2026-01-10]
    - CONVENTION: Server changes go in src/... [id:43, confidence: high]

    Args:
        memories: List of hot cache memories
        project_id: Current project ID (e.g., "owner/repo")
        max_chars: Maximum characters per memory content

    Returns:
        Formatted hot cache string
    """
    if not memories:
        return "[MEMORY: Hot cache empty - no frequently-accessed patterns yet]"

    # Build header
    repo_part = f"repo: {project_id}, " if project_id else ""
    header = f"[MEMORY: Hot Cache ({repo_part}{len(memories)} items)]"

    lines = [header]

    for memory in memories:
        lines.append(format_memory_concise(memory, max_chars=max_chars))

    # Add feedback hint
    lines.append("")
    lines.append("(If helpful, call mark_memory_used(id) to improve ranking)")

    return "\n".join(lines)


def format_hot_cache_for_injection(memories: list[Memory], max_chars: int) -> str:
    """Format hot cache memories as the stdout a Claude Code hook injects.

    Args:
        memories: Hot cache memories, already ordered by relevance
        max_chars: Content is truncated to this length with a trailing ellipsis

    Returns:
        One header line, one line per memory, and a closing instruction. An
        empty list returns an empty string so the hook injects nothing.

    Example:
        >>> format_hot_cache_for_injection([], max_chars=200)
        ''
    """
    if not memories:
        return ""

    lines = ["[MEMORY: Hot cache]"]

    for m in memories:
        content = m.content[:max_chars] + "..." if len(m.content) > max_chars else m.content
        tags_str = f" [{', '.join(m.tags[:3])}]" if m.tags else ""
        lines.append(f"- [id:{m.id}] {content}{tags_str}")

    lines.append("Call mark_memory_used(id) when one of these was useful.")

    return "\n".join(lines)
