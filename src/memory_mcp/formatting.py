"""Formatting helpers for LLM recall responses and hot-cache injection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from memory_mcp.models import Memory
from memory_mcp.scoring import ensure_utc, format_age, get_similarity_confidence, utc_now

if TYPE_CHECKING:
    from memory_mcp.responses import FormattedMemory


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

    from memory_mcp.responses import FormattedMemory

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
    """Compute time-decayed trust for a memory with usage-aware adjustment.

    Uses exponential decay based on staleness to penalize memories
    that haven't been accessed recently. Frequently-used memories
    decay slower, reflecting their proven reliability.

    Args:
        memory: Memory to compute decayed trust for

    Returns:
        Decayed trust score (0.0 to 1.0)
    """
    import math

    # Type-specific decay half-lives (days)
    # Mirrors settings defaults but simplified for helper context
    type_halflife_days = {
        "project": 90,
        "pattern": 60,
        "reference": 180,
        "conversation": 14,
        "episodic": 7,
    }
    default_halflife = 90

    halflife = type_halflife_days.get(memory.memory_type, default_halflife)
    reference_time = memory.last_accessed_at if memory.last_accessed_at else memory.created_at
    days_since_activity = max(0.0, (utc_now() - ensure_utc(reference_time)).total_seconds() / 86400)

    # Base exponential decay
    base_decay = 2 ** (-days_since_activity / halflife)

    # Usage multiplier: frequently-used memories decay slower
    # Multiplier ranges from 1.0 (unused) to 1.5 (heavily used)
    access_count = memory.access_count or 0
    usage_factor = min(1.5, 1.0 + 0.1 * math.log(max(1, access_count + 1)))

    # Apply usage factor only if there's actual decay happening
    adjusted_decay = base_decay * usage_factor if base_decay < 1.0 else base_decay

    return (memory.trust_score or 1.0) * min(1.0, adjusted_decay)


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
    # If never verified (no last_used_at), warn about it
    if not memory.last_used_at:
        return "never verified"

    days_since_use = max(0, (utc_now() - ensure_utc(memory.last_used_at)).days)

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
