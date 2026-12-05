"""Category inference, promotion rules and query intent."""

import re
from datetime import datetime, timezone

from memory_mcp.logging import get_logger

log = get_logger("categories")


# ========== Category Inference ==========

# Pattern definitions for auto-detecting memory categories
# Focus on HIGH-VALUE categories that capture non-discoverable context
# Excludes: import, command, config, api (these are already in the codebase)
#
# Temporal scope labels:
#   [durable]    - Long-lived knowledge, rarely changes (architecture, conventions)
#   [stable]     - Stable but may evolve over time (decisions, preferences)
#   [transient]  - Short-lived, session or task-specific (context, todo, bug)
_CATEGORY_PATTERNS: dict[str, list[str]] = {
    "antipattern": [
        # [durable] Negative guidance - what NOT to do (surface early in plans)
        r"\bdon't\s+(use|do|try|call|create|add|put)\b",
        r"\bnever\s+(use|do|try|call|create|add|put)\b",
        r"\bavoid\s+(using|doing|calling)\b",
        r"\b(bad|wrong|incorrect)\s+(way|approach|pattern)\b",
        r"\b(anti-?pattern|code smell)\b",
        r"\bdon't\b.*\binstead\b",
        r"\b(deprecated|obsolete|legacy)\b",
        r"\bshould\s+(not|never)\b",
    ],
    "landmine": [
        # [durable] Critical warnings about things that can break silently
        r"\b(warning|careful|watch out|beware|danger)\b",
        r"\bdon't\s+(forget|miss|skip|ignore)\b",
        r"\b(gotcha|pitfall|trap|landmine|caveat)\b",
        r"\b(easy to|easily)\s+(miss|forget|overlook|break)\b",
        r"\b(silently|quietly)\s+(fail|break|ignore)\b",
        r"\b(subtle|hidden|tricky)\s+(bug|issue|problem)\b",
    ],
    "decision": [
        # [stable] Why we chose X over Y - rationale persists even if choice changes
        r"\b(decided|chose|chosen|picked|selected|opted)\b",
        r"\b(decision|choice):\s",
        r"\b(because|reason|rationale|why)\b.*\b(chose|use|picked|decided)\b",
        r"\b(over|instead of|rather than)\b",
        r"\bwe (went with|will use|are using)\b",
        r"\btrade-?off",
    ],
    "convention": [
        # [durable] Project rules, standards, and workflow patterns
        r"\b(convention|standard|rule|guideline)\b",
        r"\b(always|never)\s+(use|do|name|put|run)\b",
        r"\b(naming|coding|style)\s+(convention|pattern|standard)\b",
        r"\bwe (always|never)\b",
        r"\bthe (rule|norm|standard|process|workflow) is\b",
        r"\b(consistent|consistency)\b",
        r"\b(first|then|after|before)\s+(you|we|i)\s+(should|need|must)\b",
    ],
    "preference": [
        # [stable] User/team preferences and recommendations
        r"\b(prefer|like|want|favor)\s+(to|using|that)\b",
        r"\b(recommend|suggest|advise|propose)\b",
        r"\bshould (use|consider|try|avoid)\b",
        r"\bbest practice\b",
        r"\b(better|worse) (to|than)\b",
        r"\b(ideal|optimal)ly?\b",
        r"\bmy (style|approach|preference)\b",
    ],
    "lesson": [
        # [stable] Learnings and discoveries - knowledge that persists
        r"\b(learned|realized|discovered|found out)\b",
        r"\b(turns out|it appears|apparently)\b",
        r"\b(insight|takeaway|lesson)\b",
        r"\b(didn't know|now know|now understand)\b",
        r"\bin hindsight\b",
    ],
    "constraint": [
        # [stable] Limitations and requirements - may change with versions/updates
        r"\b(must|cannot|can't|won't|unable)\b",
        r"\b(limitation|restriction|requirement)\b",
        r"\b(blocked by|depends on|requires)\b",
        r"\b(incompatible|unsupported)\b",
        r"\b(only works|doesn't work)\b",
        r"\b(mandatory|required|necessary)\b",
    ],
    "architecture": [
        # [durable] System design and structure - core knowledge
        r"\b(architecture|design|pattern|structure)\b",
        r"\b(component|module|layer|service)\b.*\b(responsible|handles|manages)\b",
        r"\bdata flow\b",
        r"\b(API|endpoint|route)s?\b.*\b(design|structure)\b",
        r"\b(schema|model)s?\b",
    ],
    "context": [
        # [transient] Background for current task/session
        r"\b(background|context|history)\b",
        r"\b(for reference|fyi|note that)\b",
        r"\b(previously|earlier|before this)\b",
        r"\b(the situation|the state|currently)\b",
        r"\b(at the time|back when)\b",
        r"\b(because|since|therefore|thus|hence)\b",
        r"\bthe reason\b",
    ],
    "bug": [
        # [transient] Issues and workarounds - resolved once fixed
        r"\b(bug|issue|error|problem|fix|fixed)\b",
        r"\b(workaround|hack)\b",
        r"\b(broke|broken|fails?|failed)\b",
    ],
    "todo": [
        # [transient] Future work - completed or abandoned
        r"\b(TODO|FIXME|HACK|XXX)\b",
        r"\bneed to\b",
        r"\bshould (add|fix|update|implement)\b",
    ],
    "workflow": [
        # [stable] Deployment and operational processes
        r"\b(deploy|deployment|release|rollout)\b",
        r"\b(pipeline|workflow|process|procedure)\b",
        r"\b(step\s*\d|first|then|next|finally)\b.*\b(run|execute|do)\b",
        r"\b(ssh|curl|wget)\s+",
        r"\b(staging|production|prod|uat|dev)\b.*\b(server|environment)\b",
        r"\b(script|verify|check)\b.*\b(before|after)\b",
    ],
    "snippet": [
        # [transient] Code snippets with language markers - lower value, in codebase
        r"^\[(java|python|bash|json|sql|yaml|xml|go|rust|typescript|javascript)\]",
        r"^```(java|python|bash|json|sql|yaml|xml|go|rust|typescript|javascript)",
    ],
    "command": [
        # [transient] Short CLI commands - easily discoverable, never promote
        r"^(git|npm|yarn|pnpm|uv|pip|cargo|go|make|docker|kubectl)\s+\w+$",
        r"^(cd|ls|pwd|mkdir|rm|cp|mv|cat|grep|find|chmod|chown)\s+",
        r"^\./[\w.-]+\.sh\b",
        r"^[\w-]+\s+(--\w+|\-\w)\s*$",  # command with flags only
    ],
    "reference": [
        # [stable] External resources and documentation pointers
        r"https?://\S+",
        r"\b(documentation|docs|readme|guide|tutorial)\b",
        r"\b(see|refer to|check|read)\b.*\b(file|doc|page|link)\b",
        r"\b(version|v)\s*\d+\.\d+",
    ],
    "observation": [
        # [transient] Factual findings and discoveries
        r"\bfound\s+\d+\b",
        r"\b(noticed|observed|saw|see)\s+(that|the)\b",
        r"\b(there (is|are)|it (is|has))\b",
        r"[✓✗!]\s+",
        r"\b(confirmed|verified|checked)\b",
    ],
}

# Map categories to temporal scope for retention/decay decisions
CATEGORY_TEMPORAL_SCOPE: dict[str, str] = {
    "antipattern": "durable",  # "Don't do X" persists - surface early in plans
    "landmine": "durable",  # Critical warnings persist
    "decision": "stable",  # Rationale persists even if choice changes
    "convention": "durable",  # Project rules rarely change
    "preference": "stable",  # May evolve but core preferences persist
    "lesson": "stable",  # Knowledge that persists
    "constraint": "stable",  # May change with versions
    "architecture": "durable",  # Core system knowledge
    "context": "transient",  # Session/task-specific
    "bug": "transient",  # Resolved once fixed
    "todo": "transient",  # Completed or abandoned
    "workflow": "stable",  # Deployment processes persist
    "snippet": "transient",  # Code snippets - low value, in codebase
    "reference": "stable",  # External resources persist
    "observation": "transient",  # Factual findings - session-specific
    "command": "transient",  # CLI commands - easily discoverable
}


def get_temporal_scope(category: str | None) -> str:
    """Get temporal scope for a category.

    Args:
        category: Category string or None

    Returns:
        'durable', 'stable', or 'transient' (default for unknown/None)
    """
    if category is None:
        return "stable"  # Default for uncategorized
    return CATEGORY_TEMPORAL_SCOPE.get(category, "stable")


# High-value categories that should be promoted more eagerly
# These contain critical warnings, constraints, or "don't do X" guidance
_HIGH_VALUE_CATEGORIES = {"antipattern", "landmine", "constraint"}

# Promotion threshold multipliers by category
# Higher multiplier = harder to promote (requires higher salience)
# Category promotion multipliers: lower = easier to promote (lower salience needed)
# Note: command and snippet are blocked entirely via _CATEGORY_INELIGIBLE
_CATEGORY_PROMOTION_MULTIPLIERS = {
    "antipattern": 0.6,  # Lower threshold for warnings
    "landmine": 0.6,  # Lower threshold for gotchas
    "constraint": 0.6,  # Lower threshold for rules
}

# Categories blocked from auto-promotion entirely
# command: Easily discoverable via shell history
# snippet: Transient and rarely worth hot cache space
_CATEGORY_INELIGIBLE = {"command", "snippet"}


def should_promote_category(category: str | None) -> bool:
    """Check if a category is eligible for hot cache promotion.

    Low-value categories (command, snippet) are blocked from auto-promotion:
    - Commands are easily discoverable via shell history
    - Snippets are transient and rarely worth keeping in hot cache

    Args:
        category: Memory category or None

    Returns:
        True if category can be auto-promoted, False if blocked
    """
    if category is None:
        return True
    return category not in _CATEGORY_INELIGIBLE


def get_promotion_salience_threshold(category: str | None, default_threshold: float) -> float:
    """Get salience threshold for auto-promotion based on category.

    Uses multipliers to adjust thresholds by category:
    - High-value categories (antipattern, landmine, constraint): Lower threshold
    - Low-value categories (command, snippet): Higher threshold
    - Others: Default threshold

    Args:
        category: Memory category or None
        default_threshold: Default salience threshold from settings

    Returns:
        Salience threshold to use for promotion decision
    """
    if category is None:
        return default_threshold

    multiplier = _CATEGORY_PROMOTION_MULTIPLIERS.get(category, 1.0)
    adjusted = default_threshold * multiplier

    # Clamp to reasonable bounds
    return max(0.1, min(0.95, adjusted))


def should_auto_pin(category: str | None, trust_score: float = 1.0) -> bool:
    """Check if a memory should be auto-pinned when promoted.

    Memories with constraint/guardrail content are pinned to prevent
    auto-eviction. This ensures critical project rules stay in hot cache.

    Criteria for auto-pin:
    - Category is constraint, antipattern, or landmine
    - Trust score is high (>= 0.8) indicating validated content

    Args:
        category: Memory category
        trust_score: Current trust score (0-1)

    Returns:
        True if memory should be pinned on promotion
    """
    if category not in _HIGH_VALUE_CATEGORIES:
        return False
    # Only auto-pin if trust is high (validated content)
    return trust_score >= 0.8


def get_demotion_multiplier(category: str | None) -> float:
    """Get demotion time multiplier based on category's temporal scope.

    Durable memories resist demotion longer, transient memories demote faster.

    Args:
        category: Memory category or None

    Returns:
        Multiplier for demotion_days setting (e.g., 2.0 = twice as long)
    """
    scope = get_temporal_scope(category)
    multipliers = {
        "durable": 2.0,  # 14 days -> 28 days
        "stable": 1.0,  # 14 days -> 14 days
        "transient": 0.5,  # 14 days -> 7 days
    }
    return multipliers.get(scope, 1.0)


# Category-specific TTL (time-to-staleness) for helpfulness decay
# Higher values = longer retention, lower = faster decay
_CATEGORY_TTL_DAYS: dict[str, float] = {
    "constraint": 90.0,  # Long-lived: "must use X"
    "architecture": 60.0,  # Core system knowledge
    "antipattern": 60.0,  # "Don't do X" persists
    "landmine": 60.0,  # Critical warnings persist
    "convention": 45.0,  # Project rules
    "workflow": 45.0,  # Deployment processes
    "decision": 30.0,  # May change with context
    "preference": 30.0,  # Evolves over time
    "lesson": 30.0,  # Learnings persist
    "pattern": 30.0,  # Code patterns
    "reference": 30.0,  # External links
    "todo": 14.0,  # Short-lived task items
    "bug": 14.0,  # Resolved once fixed
    "observation": 14.0,  # Session findings
    "context": 7.0,  # Very transient
    "snippet": 7.0,  # Code snippets are ephemeral
    "command": 7.0,  # CLI commands - easily re-discoverable
}


def get_category_ttl(category: str | None) -> float:
    """Get the time-to-staleness (TTL) in days for a category.

    Used for helpfulness recency decay. Memories in transient categories
    have shorter TTLs and their helpfulness decays faster.

    Args:
        category: Memory category or None

    Returns:
        TTL in days (default 30.0 for unknown/None categories)
    """
    if category is None:
        return 30.0  # Default for uncategorized
    return _CATEGORY_TTL_DAYS.get(category, 30.0)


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

    now = datetime.now(timezone.utc)
    if last_used_at.tzinfo is None:
        last_used_at = last_used_at.replace(tzinfo=timezone.utc)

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


def infer_category(content: str) -> str | None:
    """Infer category from content using pattern matching.

    Scans content for language patterns indicating category type.
    Returns the category with most matches, or None if no strong signal.

    Args:
        content: Memory content to analyze

    Returns:
        Category string (e.g., 'decision', 'architecture') or None
    """
    scores: dict[str, int] = {}

    for category, patterns in _CATEGORY_PATTERNS.items():
        score = 0
        for pattern in patterns:
            if re.search(pattern, content, re.IGNORECASE | re.MULTILINE):
                score += 1
        if score > 0:
            scores[category] = score

    if not scores:
        log.debug(
            "infer_category: no patterns matched, content_preview='{}'",
            content[:60].replace("\n", " "),
        )
        return None

    # Return category with highest score, with tie-breaker for more specific categories
    # Priority: high-value tacit knowledge first, then explicit knowledge
    priority = [
        "antipattern",  # "Don't do X" - surface early in plans
        "landmine",  # Critical: things that can break silently
        "decision",  # Why we chose X over Y
        "convention",  # Project rules and standards
        "preference",  # User/team preferences and recommendations
        "lesson",  # Learnings and discoveries
        "constraint",  # Limitations and requirements
        "architecture",  # System design
        "workflow",  # Deployment and processes
        "context",  # Background and reasoning
        "reference",  # External resources
        "observation",  # Factual findings
        "todo",  # Future work
        "bug",  # Issues
        "snippet",  # Code snippets (lowest - in codebase)
        "command",  # CLI commands (lowest - easily discoverable)
    ]
    max_score = max(scores.values())
    candidates = [cat for cat, score in scores.items() if score == max_score]

    # Pick highest priority among tied candidates
    result = next(
        (cat for cat in priority if cat in candidates), candidates[0] if candidates else None
    )

    log.debug(
        "infer_category: category='{}' score={} candidates={} content_preview='{}'",
        result,
        max_score,
        candidates,
        content[:60].replace("\n", " "),
    )
    return result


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

    for intent_name, (keywords, categories) in INTENT_PATTERNS.items():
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
