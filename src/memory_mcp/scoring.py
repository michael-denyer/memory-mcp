"""Memory scoring and decay."""

import math
import re
from datetime import datetime, timezone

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

    now = datetime.now(timezone.utc)
    if last_accessed_at.tzinfo is None:
        last_accessed_at = last_accessed_at.replace(tzinfo=timezone.utc)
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
