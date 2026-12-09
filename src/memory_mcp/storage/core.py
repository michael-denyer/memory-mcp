"""Database lifecycle and transaction ownership."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from memory_mcp.config import (
    Settings,
    effective_embedding_revision,
    ensure_data_dir,
    get_settings,
)
from memory_mcp.logging import get_logger
from memory_mcp.migrations import (
    SCHEMA,
    SCHEMA_VERSION,
    EmbeddingDimensionError,
    check_schema_version,
    get_vector_schema,
    run_migrations,
)

if TYPE_CHECKING:
    from memory_mcp.embeddings import EmbeddingEngine as EmbeddingEngineType
    from memory_mcp.embeddings import EmbeddingProvider
    from memory_mcp.ml_classification import EmbeddingClassifier

# Resolved lazily on first embedding call; kept at module scope so tests can patch it.
EmbeddingEngine: type[EmbeddingEngineType] | None = None

log = get_logger("storage")


class Database:
    """Own the connection, transaction boundary and lazy inference dependencies."""

    def __init__(
        self, settings: Settings | None = None, *, provider: EmbeddingProvider | None = None
    ):
        self.settings = settings or get_settings()
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()  # Reentrant lock for nested calls
        self._embedding_engine_instance = provider
        self._classifier_instance: EmbeddingClassifier | None = None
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

    def _restrict_db_permissions(self) -> None:
        """Restrict SQLite database and WAL/SHM sidecars to owner read/write on POSIX."""
        if os.name != "posix" or str(self.db_path) == ":memory:":
            return
        for candidate in (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            if candidate.exists():
                with suppress(OSError):
                    os.chmod(candidate, 0o600)

    def _open(self, *, repair: bool = False) -> sqlite3.Connection:
        import sqlite_vec

        ensure_data_dir(self.settings)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        try:
            self._restrict_db_permissions()
            conn.row_factory = sqlite3.Row
            check_schema_version(conn)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            self._init_schema(conn, repair=repair)
            self._restrict_db_permissions()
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
                has_vectors = bool(conn.execute("SELECT 1 FROM memory_vectors LIMIT 1").fetchone())
                revision = None if has_vectors else effective_embedding_revision(self.settings)
                self._set_embedding_model_info(
                    conn,
                    self.settings.embedding_model,
                    self.settings.embedding_dim,
                    revision,
                )

    @staticmethod
    def _stored_model(conn: sqlite3.Connection) -> str | None:
        row = conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()
        return row[0] if row else None

    @staticmethod
    def _stored_model_revision(conn: sqlite3.Connection) -> str | None:
        row = conn.execute(
            "SELECT value FROM metadata WHERE key='embedding_model_revision'"
        ).fetchone()
        if not row or not isinstance(row[0], str):
            return None
        stripped = row[0].strip()
        return stripped or None

    def _validate_vector_space(self, conn: sqlite3.Connection) -> None:
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='memory_vectors'"
        ).fetchone()[0]
        stored = self._stored_model(conn)
        has_vectors = bool(conn.execute("SELECT 1 FROM memory_vectors LIMIT 1").fetchone())
        if not stored and has_vectors:
            # Older stores did not record the model. Only assume the historical default.
            stored = Settings.model_fields["embedding_model"].default
        stored_revision = self._stored_model_revision(conn)
        configured_revision = effective_embedding_revision(self.settings)
        revision_mismatch = (
            stored_revision is not None
            and configured_revision is not None
            and stored_revision != configured_revision
        ) or (
            stored_revision is not None
            and configured_revision is None
            and stored == self.settings.embedding_model
        )
        if (
            f"FLOAT[{self.settings.embedding_dim}]" not in schema.upper()
            or (stored and stored != self.settings.embedding_model)
            or revision_mismatch
        ):
            raise EmbeddingDimensionError(
                "Embedding model, revision, or dimension mismatch. Restore the previous "
                "configuration or run memory-mcp-cli db-rebuild-vectors with the intended "
                "model, revision, and dimension."
            )
        if stored and stored_revision is None and configured_revision is not None and has_vectors:
            log.warning(
                "Existing vector index for '{}' has no recorded embedding_model_revision "
                "(configured revision: {}); run memory-mcp-cli db-rebuild-vectors to record it.",
                stored,
                configured_revision,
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

    def _set_embedding_model_info(
        self,
        conn: sqlite3.Connection,
        model: str,
        dimension: int,
        revision: str | None = None,
    ) -> None:
        """Store embedding model info using existing connection.

        Internal method that accepts an existing connection to avoid
        nested transactions when called from within another transaction.
        """
        conn.execute(
            """
            INSERT OR REPLACE INTO metadata (key, value)
            VALUES ('embedding_model', ?)
            """,
            (model,),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO metadata (key, value)
            VALUES ('embedding_dim', ?)
            """,
            (str(dimension),),
        )
        normalized_rev = revision.strip() if isinstance(revision, str) else None
        if normalized_rev:
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata (key, value)
                VALUES ('embedding_model_revision', ?)
                """,
                (normalized_rev,),
            )
        else:
            conn.execute("DELETE FROM metadata WHERE key = 'embedding_model_revision'")

    @property
    def _classifier(self) -> EmbeddingClassifier:
        with self._lock:
            if self._classifier_instance is None:
                from memory_mcp.ml_classification import get_classifier

                self._classifier_instance = get_classifier(self._embedding_engine)
            return self._classifier_instance
