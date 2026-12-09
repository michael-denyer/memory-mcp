"""Configuration settings for memory MCP server."""

import os
import stat
from contextlib import suppress
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class Settings(BaseSettings):
    """Memory MCP configuration."""

    dashboard_hosts: list[str] = Field(default_factory=list)
    dashboard_password: SecretStr | None = None
    allowed_roots: list[str] = Field(
        default_factory=list,
        description=(
            "Additional directories allowed as root_path in bootstrap_project "
            "(default: current working directory only)"
        ),
    )

    # Database
    db_path: Path = Field(
        default=Path.home() / ".memory-mcp" / "memory.db",
        description="Path to SQLite database",
    )

    # Embeddings
    embedding_model: str = Field(
        default=DEFAULT_EMBEDDING_MODEL,
        description="Sentence transformer model for embeddings",
    )
    embedding_model_revision: str | None = Field(
        default=None,
        description=(
            "Hugging Face commit SHA revision for embedding_model. "
            "Defaults to a pinned commit when using the default model."
        ),
    )
    embedding_dim: int = Field(gt=0, default=384, description="Embedding dimension")
    embedding_device: str | None = Field(
        default=None,
        description=(
            "Torch device for the sentence-transformers backend, for example cpu or mps; "
            "None lets the library choose"
        ),
    )

    # Promoted memories (backing store for hot cache)
    promoted_max_items: int = Field(gt=0, default=20, description="Maximum promoted memories")
    promoted_resource_enabled: bool = Field(
        default=False,
        description="Enable memory://promoted-memories resource",
    )
    promotion_threshold: int = Field(default=3, description="Access count to auto-promote")
    demotion_days: int = Field(default=14, description="Days without access before demotion")
    auto_promote: bool = Field(
        default=True, description="Auto-promote memories when access count reaches threshold"
    )
    auto_demote: bool = Field(
        default=True, description="Auto-demote stale hot memories during maintenance"
    )
    auto_bootstrap: bool = Field(
        default=False,
        description="Auto-bootstrap from markdown files when hot cache is empty",
    )
    hot_cache_display_max_chars: int = Field(
        default=150,
        description="Max chars per item in hot cache resource (truncates for context efficiency)",
    )

    # Hot cache scoring weights (for LRU eviction)
    hot_score_access_weight: float = Field(
        default=1.0, description="Weight for access_count in hot score"
    )
    hot_score_recency_weight: float = Field(
        default=0.5, description="Weight for recency boost in hot score"
    )
    hot_score_recency_halflife_days: float = Field(
        gt=0, default=7.0, description="Half-life in days for recency decay"
    )

    # Logging
    log_level: str = Field(default="INFO", description="Log level: DEBUG, INFO, WARNING, ERROR")
    log_format: str = Field(
        default="pretty", description="Log format: 'pretty' (human-readable) or 'json' (structured)"
    )

    # Retrieval
    default_recall_limit: int = Field(gt=0, default=5, description="Default recall result limit")
    default_confidence_threshold: float = Field(
        default=0.7, description="Default similarity threshold for recall"
    )
    high_confidence_threshold: float = Field(
        default=0.85, description="Threshold for high confidence results"
    )

    # Recall scoring weights (composite ranking)
    recall_similarity_weight: float = Field(
        default=0.7, description="Weight for semantic similarity in recall score"
    )
    recall_recency_weight: float = Field(
        default=0.2, description="Weight for recency in recall score"
    )
    recall_access_weight: float = Field(
        default=0.1, description="Weight for access count in recall score"
    )
    recall_recency_halflife_days: float = Field(
        gt=0, default=30.0, description="Half-life in days for recency decay in recall"
    )

    # Trust scoring
    trust_score_manual: float = Field(
        default=1.0, description="Trust score for manually added memories"
    )
    trust_score_mined: float = Field(default=0.7, description="Trust score for mined memories")
    trust_decay_halflife_days: float = Field(
        gt=0, default=90.0, description="Default half-life in days for trust decay"
    )
    recall_trust_weight: float = Field(
        default=0.1, description="Weight for trust score in recall ranking (0 to disable)"
    )
    recall_helpfulness_weight: float = Field(
        default=0.05,
        description="Weight for helpfulness (utility_score) in recall ranking",
    )

    # Per-memory-type trust decay rates (in days)
    # Project facts decay slowest (architecture rarely changes)
    # Patterns decay faster (code evolves)
    # Conversation facts decay fastest (context-dependent)
    trust_decay_project_days: float = Field(
        gt=0, default=180.0, description="Trust decay half-life for project memories"
    )
    trust_decay_pattern_days: float = Field(
        gt=0, default=60.0, description="Trust decay half-life for pattern memories"
    )
    trust_decay_reference_days: float = Field(
        gt=0, default=120.0, description="Trust decay half-life for reference memories"
    )
    trust_decay_conversation_days: float = Field(
        gt=0, default=30.0, description="Trust decay half-life for conversation memories"
    )
    trust_decay_episodic_days: float = Field(
        gt=0, default=7.0, description="Trust decay half-life for episodic memories"
    )

    # Confidence-weighted trust updates
    trust_auto_strengthen_on_recall: bool = Field(
        default=True, description="Auto-strengthen trust on high-similarity recall"
    )
    trust_high_similarity_threshold: float = Field(
        default=0.90, description="Similarity threshold for auto trust boost"
    )
    trust_high_similarity_boost: float = Field(
        default=0.03, description="Trust boost for high-similarity recall"
    )

    # Input limits
    max_content_length: int = Field(
        default=100_000, description="Maximum content length for memories/logs"
    )
    max_recall_limit: int = Field(default=100, description="Maximum results per recall")
    max_tags: int = Field(default=20, description="Maximum tags per memory")
    redact_secrets: bool = Field(
        default=True,
        description="Redact detected secrets before persisting memories",
    )

    # Memory retention (days before archival, 0 = never expire)
    # These control auto-cleanup of old unused memories
    retention_project_days: int = Field(
        default=0, description="Days to retain project memories (0 = forever)"
    )
    retention_pattern_days: int = Field(
        default=180, description="Days to retain pattern memories (0 = forever)"
    )
    retention_reference_days: int = Field(
        default=365, description="Days to retain reference memories (0 = forever)"
    )
    retention_conversation_days: int = Field(
        default=90, description="Days to retain conversation memories (0 = forever)"
    )
    retention_episodic_days: int = Field(
        default=7, description="Days to retain episodic memories (0 = forever)"
    )

    # Episodic memory (session-bound short-term context)
    episodic_promote_top_n: int = Field(
        default=3, description="Top N episodic memories to promote on session end"
    )
    episodic_promote_threshold: float = Field(
        default=0.6, description="Minimum salience score for episodic promotion"
    )

    # Predictive hot cache warming (enabled by default for maximum value)
    predictive_cache_enabled: bool = Field(
        default=True, description="Enable predictive hot cache pre-warming"
    )
    prediction_threshold: float = Field(
        default=0.3, description="Minimum transition probability for prediction"
    )
    max_predictions: int = Field(default=3, description="Maximum memories to predict per recall")
    sequence_decay_days: int = Field(
        default=30, description="Days before access sequence counts decay"
    )

    # Semantic deduplication
    semantic_dedup_enabled: bool = Field(
        default=True, description="Link semantic duplicates while preserving distinct text"
    )
    semantic_dedup_threshold: float = Field(
        default=0.92, description="Similarity threshold for linking near duplicates"
    )

    # Memory consolidation (MemoryBank-inspired)
    consolidation_threshold: float = Field(
        default=0.85, description="Legacy setting. Consolidation requires exact content"
    )
    consolidation_min_cluster_size: int = Field(
        default=2, description="Minimum memories in a cluster to consolidate"
    )

    # Importance scoring at admission (MemGPT-inspired)
    importance_scoring_enabled: bool = Field(
        default=True, description="Score content importance at remember() time"
    )
    importance_length_weight: float = Field(
        default=0.3, description="Weight for content length in importance score"
    )
    importance_code_weight: float = Field(
        default=0.4, description="Weight for code content in importance score"
    )
    importance_entity_weight: float = Field(
        default=0.3, description="Weight for entity density in importance score"
    )

    # ML-based category classification
    ml_classification_enabled: bool = Field(
        default=True,
        description="Use ML (embedding similarity) for category inference instead of regex",
    )
    ml_classification_threshold: float = Field(
        default=0.40,
        description="Minimum similarity to category prototype for ML classification",
    )

    # Retrieval quality tracking (RAG-inspired)
    retrieval_tracking_enabled: bool = Field(
        default=True, description="Track which recalled memories were actually used"
    )
    retrieval_auto_mark_used: bool = Field(
        default=False,
        description=(
            "Auto-mark recalled memories as used. When False (default), use "
            "mark_memory_used() to explicitly track which memories were actually helpful. "
            "Set True to assume all recalled memories are used."
        ),
    )

    # Salience scoring (Engram-inspired unified metric)
    # Combines importance + trust + access + recency for promotion/eviction decisions
    # Weights are access-heavy: hot cache exists to surface frequently-used patterns
    # Access (0.40) + Recency (0.30) = 70% usage-based, 30% content-based
    salience_importance_weight: float = Field(
        default=0.15, description="Weight for importance score in salience"
    )
    salience_trust_weight: float = Field(
        default=0.15, description="Weight for trust score in salience"
    )
    salience_access_weight: float = Field(
        default=0.40, description="Weight for normalized access count in salience"
    )
    salience_recency_weight: float = Field(
        default=0.30, description="Weight for recency in salience"
    )
    salience_recency_halflife_days: float = Field(
        gt=0, default=14.0, description="Half-life for recency decay in salience"
    )
    salience_promotion_threshold: float = Field(
        default=0.5, description="Minimum salience score for auto-promotion (0-1)"
    )

    # Multi-hop recall via knowledge graph (Engram-inspired associative recall)
    recall_expand_relations: bool = Field(
        default=False, description="Expand recall results via knowledge graph relations"
    )
    recall_max_expansion: int = Field(
        default=3, description="Maximum related memories to add per recall result"
    )
    recall_expansion_decay: float = Field(
        default=0.8, description="Score decay for expanded results (0-1)"
    )

    # Hot cache resource (session-aware active memory - what gets injected)
    hot_cache_enabled: bool = Field(default=True, description="Enable memory://hot-cache resource")
    hot_cache_max_items: int = Field(default=10, description="Maximum items in hot cache resource")
    hot_cache_recent_recalls_limit: int = Field(
        default=5, description="Recent recalls to include in hot cache"
    )
    hot_cache_predictions_limit: int = Field(
        default=3, description="Predicted memories to include in hot cache"
    )

    # Project awareness (per-project memory isolation)
    project_awareness_enabled: bool = Field(
        default=True, description="Enable automatic project detection from git"
    )
    project_filter_recall: bool = Field(
        default=True,
        description="Filter recall results to current project (with global fallback)",
    )
    project_filter_hot_cache: bool = Field(
        default=True, description="Filter hot cache to current project"
    )
    project_include_global: bool = Field(
        default=True, description="Include global (non-project) memories in results"
    )

    # Semantic clustering for display (RePo-inspired cognitive load reduction)
    clustering_display_enabled: bool = Field(
        default=True, description="Group similar memories in display contexts (hot cache, recall)"
    )
    clustering_display_threshold: float = Field(
        default=0.70,
        description="Similarity threshold for display clustering (lower than consolidation)",
    )
    clustering_min_size: int = Field(default=2, description="Minimum items to form a named cluster")
    clustering_max_clusters: int = Field(
        default=5, description="Maximum distinct clusters before remaining go to 'Other'"
    )

    # Hybrid search (combines semantic + keyword matching)
    hybrid_search_enabled: bool = Field(
        default=True,
        description="Enable hybrid search combining semantic similarity with keyword matching",
    )
    hybrid_keyword_weight: float = Field(
        default=0.3,
        description="Weight for keyword score in hybrid ranking (0-1)",
    )
    hybrid_keyword_boost_threshold: float = Field(
        gt=0,
        default=0.4,
        description="Semantic threshold below which keyword boost applies",
    )

    # Auto-link related memories on store (knowledge graph automation)
    auto_link_enabled: bool = Field(
        default=True, description="Auto-link semantically related memories on store"
    )
    auto_link_threshold: float = Field(
        default=0.75,
        description="Similarity threshold for auto-linking (lower than dedup, higher than recall)",
    )
    auto_link_max: int = Field(default=3, description="Maximum auto-links to create per new memory")

    # Legacy conflict settings contribute a related-memory threshold
    auto_detect_contradictions: bool = Field(
        default=True, description="Link potential conflicts for review"
    )
    contradiction_threshold: float = Field(
        default=0.80,
        description="Similarity threshold for linking possible conflicts for review",
    )

    # Recall mode presets
    # Precision mode: high threshold, few results, prioritize similarity
    precision_threshold: float = Field(
        default=0.8, description="Threshold for precision recall mode"
    )
    precision_limit: int = Field(gt=0, default=3, description="Limit for precision recall mode")
    precision_similarity_weight: float = Field(
        default=0.85, description="Similarity weight for precision mode"
    )
    precision_recency_weight: float = Field(
        default=0.1, description="Recency weight for precision mode"
    )
    precision_access_weight: float = Field(
        default=0.05, description="Access weight for precision mode"
    )

    # Exploratory mode: low threshold, more results, balance factors
    exploratory_threshold: float = Field(
        default=0.5, description="Threshold for exploratory recall mode"
    )
    exploratory_limit: int = Field(
        gt=0, default=10, description="Limit for exploratory recall mode"
    )
    exploratory_similarity_weight: float = Field(
        default=0.5, description="Similarity weight for exploratory mode"
    )
    exploratory_recency_weight: float = Field(
        default=0.3, description="Recency weight for exploratory mode"
    )
    exploratory_access_weight: float = Field(
        default=0.2, description="Access weight for exploratory mode"
    )

    model_config = {"env_prefix": "MEMORY_MCP_"}


# Default files to auto-detect for bootstrap (priority order).
# CLAUDE.md and .claude/CLAUDE.md are absent on purpose. Claude Code already
# injects them, so seeding them duplicates context.
BOOTSTRAP_DEFAULT_FILES = (
    "README.md",
    "README",
    "CONTRIBUTING.md",
    "docs/README.md",
    "ARCHITECTURE.md",
)


def find_bootstrap_files(root: Path) -> list[Path]:
    """Find existing bootstrap files in a directory.

    Args:
        root: Directory to search for documentation files.

    Returns:
        List of existing file paths, in priority order.
    """
    return [root / f for f in BOOTSTRAP_DEFAULT_FILES if (root / f).exists()]


def effective_embedding_revision(settings: Settings) -> str | None:
    """Return the effective Hugging Face revision for the configured embedding model."""
    revision = settings.embedding_model_revision
    if revision is None:
        if settings.embedding_model == DEFAULT_EMBEDDING_MODEL:
            return DEFAULT_EMBEDDING_MODEL_REVISION
        return None
    stripped = revision.strip()
    return stripped or None


def get_settings() -> Settings:
    """Get settings instance."""
    return Settings()


def ensure_data_dir(settings: Settings) -> None:
    """Ensure the database directory exists, tightening mode only for new or dedicated dirs."""
    if str(settings.db_path) == ":memory:":
        return
    data_dir = settings.db_path.parent
    created = False
    try:
        data_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        created = True
    except FileExistsError:
        if not data_dir.is_dir():
            raise
    if os.name != "posix":
        return
    with suppress(OSError):
        default_dir = (Path.home() / ".memory-mcp").resolve()
        is_dedicated_default = data_dir.resolve() == default_dir
        if created or is_dedicated_default:
            st = data_dir.stat()
            if st.st_uid == os.getuid() and not (st.st_mode & stat.S_ISVTX):
                os.chmod(data_dir, 0o700)
