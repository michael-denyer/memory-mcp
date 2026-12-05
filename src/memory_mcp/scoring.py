"""UTC time helpers and importance, salience, helpfulness, and intent scoring."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

from memory_mcp.categorization import get_category_ttl
from memory_mcp.config import Settings
from memory_mcp.logging import get_logger
from memory_mcp.models import MemoryType


def trust_halflife(settings: Settings, memory_type: MemoryType | None) -> float:
    return {
        MemoryType.PROJECT: settings.trust_decay_project_days,
        MemoryType.PATTERN: settings.trust_decay_pattern_days,
        MemoryType.REFERENCE: settings.trust_decay_reference_days,
        MemoryType.CONVERSATION: settings.trust_decay_conversation_days,
        MemoryType.EPISODIC: settings.trust_decay_episodic_days,
    }.get(memory_type, settings.trust_decay_halflife_days)


def decayed_trust(base: float, activity: datetime, accesses: int, halflife: float) -> float:
    decay, _ = _compute_recency_score(activity, halflife)
    usage = min(1.5, 1 + 0.1 * math.log1p(max(0, accesses)))
    return base * min(1.0, decay * usage)


log = get_logger("scoring")


def utc_now() -> datetime:
    """Return current UTC time as a timezone-aware datetime."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Treat naive datetimes as UTC (matching SQLite CURRENT_TIMESTAMP)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_age(created_at: datetime) -> str:
    """Format memory age as human-readable string."""
    delta = utc_now() - ensure_utc(created_at)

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


def get_bayesian_helpfulness(
    used_count: int,
    retrieved_count: int,
    alpha: float = 1.0,
    beta: float = 3.0,
) -> float:
    """Compute Bayesian helpfulness rate using Beta-Binomial posterior.

    Uses the formula: (used + α) / (retrieved + α + β)

    This provides smooth handling of cold start:
    - 0 used, 0 retrieved → 0.25 (benefit of doubt)
    - 0 used, 5 retrieved → 0.125 (evidence of low utility)
    - 2 used, 5 retrieved → 0.33 (decent signal)
    - 5 used, 10 retrieved → 0.43 (strong signal)

    Args:
        used_count: Number of times memory was marked as used/helpful
        retrieved_count: Number of times memory was returned in recall
        alpha: Prior successes (default 1.0, optimistic)
        beta: Prior failures (default 3.0, assumes 25% base rate)

    Returns:
        Estimated helpfulness rate between 0 and 1
    """
    result = (used_count + alpha) / (retrieved_count + alpha + beta)

    log.debug(
        "get_bayesian_helpfulness: rate={:.3f} (used={}, retrieved={}, alpha={}, beta={})",
        result,
        used_count,
        retrieved_count,
        alpha,
        beta,
    )

    return result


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


def compute_helpfulness_with_decay(
    utility_score: float,
    last_used_at: datetime | None,
    category: str | None = None,
    decay_base: float = 0.95,
) -> float:
    """Apply category-aware recency decay to helpfulness score.

    Uses the formula: utility_score * decay_base^(days_since_use / category_ttl)

    This ensures:
    - Recently used memories maintain high helpfulness
    - Transient categories (todo, bug, context) decay faster
    - Durable categories (constraint, architecture) decay slower
    - Never-used memories (last_used_at = None) get slight penalty (0.8x)

    Args:
        utility_score: Bayesian helpfulness from usage tracking
        last_used_at: When the memory was last marked as used
        category: Memory category for TTL lookup
        decay_base: Base decay rate (default 0.95)

    Returns:
        Helpfulness score with decay applied (0-1)
    """
    if last_used_at is None:
        # Never used - apply slight penalty but don't zero out
        # This gives cold-start memories a chance
        result = utility_score * 0.8
        log.debug(
            "compute_helpfulness_with_decay: result={:.3f} (utility={:.3f}, penalty=0.8)",
            result,
            utility_score,
        )
        return result

    ttl_days = get_category_ttl(category)

    now = datetime.now(UTC)
    if last_used_at.tzinfo is None:
        last_used_at = last_used_at.replace(tzinfo=UTC)

    days_since_use = (now - last_used_at).total_seconds() / 86400
    decay = decay_base ** (days_since_use / ttl_days)
    result = utility_score * decay

    log.debug(
        "compute_helpfulness_with_decay: result={:.3f} (utility={:.3f}, decay={:.3f}, "
        "days_since={:.1f}, ttl={}, category={})",
        result,
        utility_score,
        decay,
        days_since_use,
        ttl_days,
        category,
    )

    return result


# ========== Importance Scoring (MemGPT-inspired) ==========

# Pattern definitions for importance scoring
_CODE_INDICATORS = [
    r"```",  # Code blocks
    r"def\s+\w+\s*\(",  # Python functions
    r"class\s+\w+",  # Classes
    r"import\s+\w+",  # Imports
    r"function\s+\w+",  # JS functions
    r"\w+\s*=\s*['\"]",  # Assignments
    r"npm\s+\w+|pip\s+\w+|uv\s+\w+",  # Package commands
    r"git\s+\w+",  # Git commands
]

_ENTITY_PATTERNS = [
    r"/[\w/.-]+",  # File paths
    r"https?://\S+",  # URLs
    r"[A-Z][a-z]+(?:[A-Z][a-z]+)+",  # CamelCase names
    r"\b[A-Z]{2,}\b",  # ACRONYMS
    r"\b\d+\.\d+\.\d+\b",  # Version numbers
    r"@\w+",  # Mentions/decorators
]


def _compute_length_score(length: int) -> float:
    """Compute length-based importance score (optimal around 200-500 chars)."""
    if length < 20:
        return 0.2  # Too short, low value
    if length < 100:
        return 0.5
    if length < 500:
        return 1.0  # Sweet spot
    if length < 2000:
        return 0.8  # Still good but might be verbose
    return 0.6  # Very long, might need summarization


def _count_pattern_matches(content: str, patterns: list[str]) -> int:
    """Count how many patterns match in the content."""
    return sum(1 for pat in patterns if re.search(pat, content))


def compute_importance_score(
    content: str,
    length_weight: float = 0.3,
    code_weight: float = 0.4,
    entity_weight: float = 0.3,
) -> float:
    """Compute importance score for content at admission time.

    Uses simple heuristics to estimate content value:
    - Length factor: Longer content often has more information
    - Code factor: Code blocks/patterns are high-value
    - Entity factor: Named entities, paths, URLs indicate specificity

    Args:
        content: The memory content to score
        length_weight: Weight for length component (0-1)
        code_weight: Weight for code detection component (0-1)
        entity_weight: Weight for entity density component (0-1)

    Returns:
        Importance score between 0.0 and 1.0
    """
    return get_importance_breakdown(content, length_weight, code_weight, entity_weight)["score"]


def get_importance_breakdown(
    content: str,
    length_weight: float = 0.3,
    code_weight: float = 0.4,
    entity_weight: float = 0.3,
) -> dict:
    """Get detailed breakdown of importance score components.

    Useful for debugging and transparency.
    """
    length = len(content)
    length_score = _compute_length_score(length)
    code_matches = _count_pattern_matches(content, _CODE_INDICATORS)
    code_score = min(1.0, code_matches * 0.25)
    entity_matches = _count_pattern_matches(content, _ENTITY_PATTERNS)
    entity_score = min(1.0, entity_matches * 0.2)

    total = length_score * length_weight + code_score * code_weight + entity_score * entity_weight

    return {
        "score": round(min(1.0, max(0.0, total)), 3),
        "length": {"chars": length, "score": length_score, "weight": length_weight},
        "code": {"matches": code_matches, "score": code_score, "weight": code_weight},
        "entities": {
            "matches": entity_matches,
            "score": entity_score,
            "weight": entity_weight,
        },
    }


# ========== Salience Scoring (Engram-inspired) ==========


def _compute_recency_score(
    last_accessed_at: datetime | None, halflife_days: float
) -> tuple[float, float | None]:
    """Compute recency score with exponential decay.

    Args:
        last_accessed_at: When last accessed (None if never)
        halflife_days: Half-life for recency decay

    Returns:
        Tuple of (recency_score, days_since_access or None)
    """
    if not last_accessed_at:
        return 0.0, None

    now = datetime.now(UTC)
    if last_accessed_at.tzinfo is None:
        last_accessed_at = last_accessed_at.replace(tzinfo=UTC)
    days_since = (now - last_accessed_at).total_seconds() / 86400
    score = 2 ** (-days_since / halflife_days)
    return score, days_since


def compute_salience_score(
    importance_score: float,
    trust_score: float,
    access_count: int,
    last_accessed_at: datetime | None,
    importance_weight: float = 0.15,
    trust_weight: float = 0.15,
    access_weight: float = 0.40,
    recency_weight: float = 0.30,
    recency_halflife_days: float = 14.0,
    max_access_count: int = 20,
) -> float:
    """Compute unified salience score for promotion/eviction decisions.

    Combines multiple signals into a single metric (Engram-inspired):
    - Importance: Content-based value (code, entities, length)
    - Trust: Confidence in accuracy (decays over time, boosted by use)
    - Access: Usage frequency (normalized)
    - Recency: How recently accessed (exponential decay)

    Args:
        importance_score: Admission-time importance (0-1)
        trust_score: Current trust score (0-1)
        access_count: Number of times accessed
        last_accessed_at: When last accessed (None if never)
        importance_weight: Weight for importance component
        trust_weight: Weight for trust component
        access_weight: Weight for access component
        recency_weight: Weight for recency component
        recency_halflife_days: Half-life for recency decay
        max_access_count: Access count that maps to 1.0 (for normalization)

    Returns:
        Salience score between 0.0 and 1.0
    """
    access_normalized = min(1.0, access_count / max_access_count)
    recency_score, _ = _compute_recency_score(last_accessed_at, recency_halflife_days)

    salience = (
        importance_score * importance_weight
        + trust_score * trust_weight
        + access_normalized * access_weight
        + recency_score * recency_weight
    )
    result = round(min(1.0, max(0.0, salience)), 3)

    log.debug(
        "compute_salience_score: salience={:.3f} (importance={:.2f}*{}, trust={:.2f}*{}, "
        "access={:.2f}*{}, recency={:.2f}*{})",
        result,
        importance_score,
        importance_weight,
        trust_score,
        trust_weight,
        access_normalized,
        access_weight,
        recency_score,
        recency_weight,
    )

    return result


def get_salience_breakdown(
    importance_score: float,
    trust_score: float,
    access_count: int,
    last_accessed_at: datetime | None,
    importance_weight: float = 0.15,
    trust_weight: float = 0.15,
    access_weight: float = 0.40,
    recency_weight: float = 0.30,
    recency_halflife_days: float = 14.0,
    max_access_count: int = 20,
) -> dict:
    """Get detailed breakdown of salience score components.

    Useful for debugging and transparency.
    """
    access_normalized = min(1.0, access_count / max_access_count)
    recency_score, days_since_access = _compute_recency_score(
        last_accessed_at, recency_halflife_days
    )

    salience = compute_salience_score(
        importance_score,
        trust_score,
        access_count,
        last_accessed_at,
        importance_weight,
        trust_weight,
        access_weight,
        recency_weight,
        recency_halflife_days,
        max_access_count,
    )

    return {
        "salience": salience,
        "importance": {
            "score": importance_score,
            "weight": importance_weight,
            "component": round(importance_score * importance_weight, 3),
        },
        "trust": {
            "score": trust_score,
            "weight": trust_weight,
            "component": round(trust_score * trust_weight, 3),
        },
        "access": {
            "count": access_count,
            "normalized": round(access_normalized, 3),
            "weight": access_weight,
            "component": round(access_normalized * access_weight, 3),
        },
        "recency": {
            "days_since": round(days_since_access, 1) if days_since_access else None,
            "score": round(recency_score, 3),
            "weight": recency_weight,
            "component": round(recency_score * recency_weight, 3),
        },
    }


# ========== Query Intent Detection ==========

# Intent patterns map keyword patterns to preferred categories
# Categories listed in priority order (first is most preferred)
INTENT_PATTERNS: dict[str, tuple[list[str], list[str]]] = {
    # (keywords, preferred_categories)
    "debugging": (
        ["bug", "fix", "error", "issue", "broken", "fail", "crash", "exception"],
        ["bug", "antipattern", "landmine", "pattern"],
    ),
    "howto": (
        ["how to", "how do i", "how can i", "how should i", "what is the way"],
        ["reference", "pattern", "command", "snippet"],
    ),
    "architecture": (
        ["architecture", "design", "structure", "pattern", "layout", "organize"],
        ["architecture", "project", "decision"],
    ),
    "decision": (
        ["why", "decision", "chose", "choice", "rationale", "reason", "tradeoff"],
        ["decision", "constraint", "lesson"],
    ),
    "convention": (
        ["rule", "convention", "conventions", "standard", "guideline", "best practice", "style"],
        ["convention", "constraint", "preference"],
    ),
    "setup": (
        ["setup", "install", "configure", "config", "env", "environment"],
        ["reference", "command", "project"],
    ),
    "api": (
        ["api", "endpoint", "route", "request", "response", "rest", "graphql"],
        ["reference", "pattern", "api"],
    ),
    "todo": (
        ["todo", "task", "remaining", "pending", "next", "backlog"],
        ["todo", "bug"],
    ),
}


def infer_query_intent(query: str) -> dict[str, float]:
    """Infer intent from query keywords to boost matching memory categories.

    Returns a dict of category → boost score (0.0 to 1.0).
    Categories matching query intent get a boost in recall ranking.

    This is a cheap heuristic (regex-based) that adds no latency.
    It's NOT a filter - just a ranking signal.

    Args:
        query: Search query string

    Returns:
        Dict mapping category names to boost scores (0.0-1.0).
        Empty dict if no intent detected.

    Example:
        >>> infer_query_intent("how to fix authentication bug")
        {'bug': 0.5, 'antipattern': 0.4, 'landmine': 0.3, 'pattern': 0.2,
         'reference': 0.5, 'pattern': 0.4, 'command': 0.3, 'snippet': 0.2}
    """
    import re

    query_lower = query.lower()
    category_boosts: dict[str, float] = {}

    for _intent_name, (keywords, categories) in INTENT_PATTERNS.items():
        # Check if any keyword matches
        for keyword in keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", query_lower):
                # Keyword matched - add boosts for preferred categories
                # First category gets highest boost, decreasing for later ones
                for i, category in enumerate(categories):
                    # Boost decays: 0.5, 0.4, 0.3, 0.2 for positions 0, 1, 2, 3
                    boost = max(0.2, 0.5 - (i * 0.1))
                    # Take max if category already has a boost (from another intent)
                    category_boosts[category] = max(category_boosts.get(category, 0), boost)
                break  # Only match first keyword per intent

    return category_boosts


def compute_intent_boost(
    category: str | None,
    intent_boosts: dict[str, float],
    max_boost: float = 0.15,
) -> float:
    """Compute intent-based ranking boost for a memory.

    Args:
        category: Memory's category (e.g., "bug", "convention")
        intent_boosts: Intent boosts from infer_query_intent()
        max_boost: Maximum boost to apply (default 0.15 = 15% boost)

    Returns:
        Boost value to add to composite score (0.0 to max_boost)
    """
    if not category or not intent_boosts:
        return 0.0

    # Get boost for this category (if any)
    raw_boost = intent_boosts.get(category, 0.0)

    # Scale to max_boost
    return raw_boost * max_boost / 0.5  # 0.5 is max raw boost
