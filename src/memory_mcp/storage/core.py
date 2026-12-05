"""Core Storage class combining all mixins."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import sqlite_vec

from memory_mcp.config import Settings, ensure_data_dir, get_settings
from memory_mcp.logging import get_logger
from memory_mcp.migrations import (
    SCHEMA,
    SCHEMA_VERSION,
    EmbeddingDimensionError,
    SchemaVersionError,
    check_schema_version,
    get_vector_schema,
    run_migrations,
)

# Import all mixins
from memory_mcp.storage.audit import AuditMixin
from memory_mcp.storage.bootstrap import BootstrapMixin
from memory_mcp.storage.consolidation import ConsolidationMixin
from memory_mcp.storage.hot_cache import HotCacheMixin
from memory_mcp.storage.injection_tracking import InjectionTrackingMixin
from memory_mcp.storage.maintenance import MaintenanceMixin
from memory_mcp.storage.memory_crud import MemoryCrudMixin, ValidationError
from memory_mcp.storage.predictions import PredictionsMixin
from memory_mcp.storage.relationships import RelationshipsMixin
from memory_mcp.storage.retrieval import RetrievalMixin
from memory_mcp.storage.search import SearchMixin
from memory_mcp.storage.sessions import SessionsMixin
from memory_mcp.storage.trust import TrustMixin

if TYPE_CHECKING:
    from memory_mcp.embeddings import EmbeddingEngine as EmbeddingEngineType
    from memory_mcp.embeddings import EmbeddingProvider

# Resolved lazily on first embedding call; kept at module scope so tests can patch it.
EmbeddingEngine: type[EmbeddingEngineType] | None = None

log = get_logger("storage")


class Storage(
    AuditMixin,
    TrustMixin,
    MaintenanceMixin,
    RetrievalMixin,
    RelationshipsMixin,
    SessionsMixin,
    HotCacheMixin,
    ConsolidationMixin,
    MemoryCrudMixin,
    SearchMixin,
    PredictionsMixin,
    BootstrapMixin,
    InjectionTrackingMixin,
):
    """SQLite storage manager with thread-safe connection handling.

    Combines functionality from all mixins:
    - AuditMixin: Audit logging for destructive operations
    - TrustMixin: Trust score management and history
    - MaintenanceMixin: Database maintenance operations
    - RetrievalMixin: RAG-inspired retrieval tracking
    - RelationshipsMixin: Knowledge graph relationships
    - SessionsMixin: Session management and episodic memory
    - HotCacheMixin: Hot cache operations
    - ConsolidationMixin: Memory consolidation
    - MemoryCrudMixin: Memory CRUD operations
    - SearchMixin: Vector search and recall
    - PredictionsMixin: Predictive cache warming
    - BootstrapMixin: Bootstrap from files
    - InjectionTrackingMixin: Track hot cache injections
    """

    def __init__(
        self, settings: Settings | None = None, *, provider: EmbeddingProvider | None = None
    ):
        self.settings = settings or get_settings()
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()  # Reentrant lock for nested calls
        self._embedding_engine_instance = provider
        log.info("Storage initialized with db_path={}", self.settings.db_path)

    @property
    def _embedding_engine(self) -> EmbeddingProvider:
        """Settings-aware embedding engine, built on first use.

        Deferred so that SQL-only callers such as the hot-cache hook never pay
        the model or numpy import cost.
        """
        with self._lock:
            if self._embedding_engine_instance is None:
                engine_cls = EmbeddingEngine
                if engine_cls is None:
                    from memory_mcp.embeddings import EmbeddingEngine as _EmbeddingEngine

                    engine_cls = _EmbeddingEngine
                self._embedding_engine_instance = engine_cls(self.settings)
            return self._embedding_engine_instance

    @property
    def db_path(self) -> Path:
        return self.settings.db_path

    def _open(self, *, repair: bool = False) -> sqlite3.Connection:
        ensure_data_dir(self.settings)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            check_schema_version(conn)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            self._init_schema(conn, repair=repair)
            return conn
        except BaseException:
            conn.close()
            raise

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open()
        return self._conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._get_connection()

    @contextmanager
    def _repair_connection(self) -> Iterator[sqlite3.Connection]:
        """Only explicit vector maintenance may open an old vector space."""
        with self._lock:
            conn = self._conn or self._open(repair=True)
            try:
                if conn.in_transaction:
                    raise RuntimeError("Vector maintenance requires its own transaction")
                yield conn
            finally:
                if conn is not self._conn:
                    conn.close()

    def _init_schema(self, conn: sqlite3.Connection, *, repair: bool) -> None:
        # Start inside executescript so its implicit commit cannot split migration.
        with conn:
            conn.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
            check_schema_version(conn)
            conn.execute(get_vector_schema(self.settings.embedding_dim))
            if not repair:
                self._validate_vector_space(conn)
            version = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] or 0
            if version < SCHEMA_VERSION:
                run_migrations(conn, version, self.settings)
                conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
            if not repair and not self._stored_model(conn):
                self._set_embedding_model_info(
                    conn, self.settings.embedding_model, self.settings.embedding_dim
                )

    @staticmethod
    def _stored_model(conn: sqlite3.Connection) -> str | None:
        row = conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()
        return row[0] if row else None

    def _validate_vector_space(self, conn: sqlite3.Connection) -> None:
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='memory_vectors'"
        ).fetchone()[0]
        stored = self._stored_model(conn)
        if not stored and conn.execute("SELECT 1 FROM memory_vectors LIMIT 1").fetchone():
            # Older stores did not record the model. Only assume the historical default.
            stored = Settings.model_fields["embedding_model"].default
        if f"FLOAT[{self.settings.embedding_dim}]" not in schema.upper() or (
            stored and stored != self.settings.embedding_model
        ):
            raise EmbeddingDimensionError(
                "Embedding model or dimension mismatch. Restore the previous configuration "
                "or run memory-mcp-cli db-rebuild-vectors with the intended model and dimension."
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """The outermost writer owns the commit. Nested failures undo their own work."""
        with self._connection() as conn:
            if conn.in_transaction:
                conn.execute("SAVEPOINT nested")
                try:
                    yield conn
                except BaseException:
                    conn.execute("ROLLBACK TO nested")
                    raise
                finally:
                    conn.execute("RELEASE nested")
            else:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    yield conn

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None

    def get_schema_version(self) -> int:
        """Get current database schema version."""
        with self._connection() as conn:
            result = conn.execute(
                "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
            ).fetchone()
            return result[0] if result else 0


# Re-export for backwards compatibility
__all__ = [
    "Storage",
    "ValidationError",
    "SchemaVersionError",
    "EmbeddingDimensionError",
]
