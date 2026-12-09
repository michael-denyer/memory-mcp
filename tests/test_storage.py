"""Tests for memory admission and persistence."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import patch

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemorySource,
    MemoryType,
    RelationType,
    Storage,
    ValidationError,
)


def test_store_and_get_memory(storage):
    """Test storing and retrieving a memory."""
    memory_id, is_new = storage.store_memory(
        content="Test content",
        memory_type=MemoryType.PROJECT,
        tags=["test", "example"],
    )
    assert is_new is True

    memory = storage.get_memory(memory_id)
    assert memory is not None
    assert memory.content == "Test content"
    assert memory.memory_type == MemoryType.PROJECT
    assert set(memory.tags) == {"test", "example"}
    assert memory.source == MemorySource.MANUAL


def test_recall_semantic_search(storage):
    """Test semantic search recall."""
    storage.store_memory(
        "PostgreSQL database with pgvector extension",
        MemoryType.PROJECT,
        tags=["database"],
    )
    storage.store_memory(
        "Authentication uses JWT tokens",
        MemoryType.PROJECT,
        tags=["auth"],
    )

    # Search with low threshold (0.2 to accommodate mock embeddings)
    result = storage.recall("database setup", threshold=0.2)
    assert len(result.memories) > 0
    assert "database" in result.memories[0].tags


def test_hot_cache_promotion(storage):
    """Test promoting to hot cache."""
    memory_id, _ = storage.store_memory("Hot content", MemoryType.PATTERN)

    assert not storage.get_memory(memory_id).is_hot

    storage.promote_to_hot(memory_id)
    assert storage.get_memory(memory_id).is_hot

    hot_memories = storage.get_hot_memories()
    assert len(hot_memories) == 1
    assert hot_memories[0].id == memory_id


def test_delete_memory(storage):
    """Test deleting a memory."""
    memory_id, _ = storage.store_memory("To delete", MemoryType.PROJECT)
    assert storage.get_memory(memory_id) is not None

    storage.delete_memory(memory_id)
    assert storage.get_memory(memory_id) is None


def test_recall_confidence_gating(storage):
    """Test confidence gating in recall."""
    storage.store_memory("Very specific content about XYZ123", MemoryType.PROJECT)

    # High threshold should gate out low-similarity results
    result = storage.recall("completely unrelated query ABC", threshold=0.9)
    assert result.confidence == "low"
    assert len(result.memories) == 0


def test_list_memories_project_filter(storage):
    """Test list_memories with project_id filter.

    This enables the dashboard to show memories filtered by project while
    still including global memories (those with NULL project_id).
    """
    # Create memories for different projects and global
    storage.store_memory("Project A memory", MemoryType.PROJECT, project_id="project-a")
    storage.store_memory("Project B memory", MemoryType.PROJECT, project_id="project-b")
    storage.store_memory("Global memory", MemoryType.PROJECT)  # No project_id

    # List all memories (no filter)
    all_memories = storage.list_memories()
    assert len(all_memories) == 3

    # List project A memories (should include global)
    a_memories = storage.list_memories(project_id="project-a")
    assert len(a_memories) == 2
    contents = {m.content for m in a_memories}
    assert "Project A memory" in contents
    assert "Global memory" in contents
    assert "Project B memory" not in contents

    # List project B memories (should include global)
    b_memories = storage.list_memories(project_id="project-b")
    assert len(b_memories) == 2
    contents = {m.content for m in b_memories}
    assert "Project B memory" in contents
    assert "Global memory" in contents
    assert "Project A memory" not in contents


def test_list_memories_project_and_type_filter(storage):
    """Test list_memories with both project_id and memory_type filters."""
    # Create memories with different types and projects
    storage.store_memory("Project A fact", MemoryType.PROJECT, project_id="project-a")
    storage.store_memory("Project A pattern", MemoryType.PATTERN, project_id="project-a")
    storage.store_memory("Global fact", MemoryType.PROJECT)
    storage.store_memory("Project B fact", MemoryType.PROJECT, project_id="project-b")

    # Filter by project and type
    a_facts = storage.list_memories(memory_type=MemoryType.PROJECT, project_id="project-a")
    assert len(a_facts) == 2  # Project A fact + Global fact
    contents = {m.content for m in a_facts}
    assert "Project A fact" in contents
    assert "Global fact" in contents
    assert "Project A pattern" not in contents


class TestStorageValidation:
    """Tests for storage layer input validation."""

    def test_store_memory_empty_content_raises(self, storage):
        """Empty content should raise ValidationError."""
        with pytest.raises(ValidationError, match="cannot be empty"):
            storage.store_memory("", MemoryType.PROJECT)

        with pytest.raises(ValidationError, match="cannot be empty"):
            storage.store_memory("   ", MemoryType.PROJECT)

    def test_store_memory_content_too_long_raises(self, tmp_path):
        """Content exceeding max length should raise ValidationError."""
        settings = Settings(db_path=tmp_path / "test.db", max_content_length=100)
        stor = Storage(settings)
        with pytest.raises(ValidationError, match="too long"):
            stor.store_memory("x" * 101, MemoryType.PROJECT)
        stor.close()

    def test_store_memory_too_many_tags_raises(self, tmp_path):
        """Too many tags should raise ValidationError."""
        settings = Settings(db_path=tmp_path / "test.db", max_tags=3)
        stor = Storage(settings)
        with pytest.raises(ValidationError, match="Too many tags"):
            stor.store_memory("content", MemoryType.PROJECT, tags=["a", "b", "c", "d"])
        stor.close()

    def test_store_memory_tags_normalized(self, storage):
        """Tags should be stripped and empty tags filtered."""
        memory_id, _ = storage.store_memory(
            "content", MemoryType.PROJECT, tags=["  valid  ", "", "  ", "good"]
        )
        memory = storage.get_memory(memory_id)
        assert set(memory.tags) == {"valid", "good"}

    def test_validation_error_is_value_error(self, storage):
        """ValidationError is a ValueError subclass for compatibility."""
        with pytest.raises(ValueError):
            storage.store_memory("", MemoryType.PROJECT)


class TestSemanticDeduplication:
    """Tests for semantic deduplication on store."""

    @pytest.fixture
    def dedup_storage(self, tmp_path):
        """Storage with semantic deduplication enabled (default)."""
        settings = Settings(
            db_path=tmp_path / "dedup.db",
            semantic_dedup_enabled=True,
            semantic_dedup_threshold=0.92,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    @pytest.fixture
    def dedup_disabled_storage(self, tmp_path):
        """Storage with semantic deduplication disabled."""
        settings = Settings(
            db_path=tmp_path / "no_dedup.db",
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_identical_content_merges(self, dedup_storage):
        """Identical content should merge (similarity=1.0)."""
        content = "Project uses Python 3.12 with FastAPI"
        mid1, is_new1 = dedup_storage.store_memory(content, MemoryType.PROJECT)
        mid2, is_new2 = dedup_storage.store_memory(content, MemoryType.PROJECT)

        assert is_new1 is True
        assert is_new2 is False  # Merged
        assert mid1 == mid2

        # Access count should be incremented
        memory = dedup_storage.get_memory(mid1)
        assert memory.access_count == 1  # Original + 1 merge

    def test_very_similar_content_survives(self, dedup_storage):
        """Very similar text still represents a distinct record."""
        content1 = "The project uses Python 3.12"
        content2 = "This project uses Python 3.12"

        mid1, is_new1 = dedup_storage.store_memory(content1, MemoryType.PROJECT)
        mid2, is_new2 = dedup_storage.store_memory(content2, MemoryType.PROJECT)

        assert is_new1 and is_new2 and mid1 != mid2

    def test_different_content_stays_separate(self, dedup_storage):
        """Different content should create separate memories."""
        content1 = "Python is a programming language"
        content2 = "The weather today is sunny and warm"

        mid1, is_new1 = dedup_storage.store_memory(content1, MemoryType.PROJECT)
        mid2, is_new2 = dedup_storage.store_memory(content2, MemoryType.PROJECT)

        assert is_new1 is True
        assert is_new2 is True
        assert mid1 != mid2

    @pytest.mark.parametrize("other", ["4318", "4317 is forbidden", "43"])
    def test_similar_facts_survive_even_at_identical_cosine(self, dedup_storage, other):

        s = dedup_storage
        text = "The production telemetry port is "
        vector = s._embedding_engine.embed(text)
        with patch.object(s._embedding_engine, "embed", return_value=vector):
            first, _ = s.store_memory(text + "4317", MemoryType.PROJECT)
            second, created = s.store_memory(text + other, MemoryType.PROJECT)
        assert created and first != second
        assert s.get_memory(first).content.endswith("4317")
        assert s.get_memory(second).content.endswith(other)
        assert not s.run_consolidation()["memories_deleted"]

    def test_tags_merged_on_dedup(self, dedup_storage):
        """Tags should be merged when deduplicating."""
        content = "Project uses FastAPI for the REST API"

        mid1, _ = dedup_storage.store_memory(content, MemoryType.PROJECT, tags=["api", "rest"])
        mid2, _ = dedup_storage.store_memory(
            content, MemoryType.PROJECT, tags=["fastapi", "backend"]
        )

        # If merged, all tags should be present
        if mid1 == mid2:
            memory = dedup_storage.get_memory(mid1)
            assert "api" in memory.tags
            assert "fastapi" in memory.tags

    def test_dedup_disabled_creates_separate_similar_memories(self, dedup_disabled_storage):
        """With semantic dedup disabled, similar (but not identical) content stays separate.

        Note: Exact duplicates are still deduplicated by content_hash (separate feature).
        Semantic dedup is about merging *similar* content, not exact matches.
        """
        content1 = "The project uses Python 3.12"
        content2 = "This project uses Python 3.12"  # Very similar but different hash

        mid1, is_new1 = dedup_disabled_storage.store_memory(content1, MemoryType.PROJECT)
        mid2, is_new2 = dedup_disabled_storage.store_memory(content2, MemoryType.PROJECT)

        assert is_new1 is True
        assert is_new2 is True  # With dedup disabled, similar content is NOT merged
        assert mid1 != mid2

    def test_empty_storage_no_merge(self, dedup_storage):
        """First memory in empty storage should always create new."""
        content = "First memory"
        mid, is_new = dedup_storage.store_memory(content, MemoryType.PROJECT)

        assert is_new is True
        assert mid > 0

    def test_dedup_threshold_respected(self, tmp_path):
        """Different thresholds should affect merge behavior."""
        # Very strict threshold (0.99) - almost nothing merges
        strict_settings = Settings(
            db_path=tmp_path / "strict.db",
            semantic_dedup_enabled=True,
            semantic_dedup_threshold=0.99,
        )
        strict_storage = Storage(strict_settings)

        content1 = "Python testing with pytest"
        content2 = "Python testing using pytest"

        mid1, _ = strict_storage.store_memory(content1, MemoryType.PROJECT)
        mid2, _ = strict_storage.store_memory(content2, MemoryType.PROJECT)

        # With 0.99 threshold, these likely won't merge (different content)
        # Verify both memories exist as separate entries
        assert mid1 != mid2
        strict_storage.close()

    def test_cross_project_same_content_stays_separate(self, tmp_path):
        """Same content in different projects should create separate memories.

        This tests the fix for project-aware dedup: previously, identical content
        across projects would collide on the global content_hash UNIQUE constraint.
        With project-scoped dedup, the same content can exist in multiple projects.
        """
        settings = Settings(
            db_path=tmp_path / "cross_project.db",
            project_awareness_enabled=True,
            semantic_dedup_enabled=True,
        )
        storage = Storage(settings)

        content = "This project uses FastAPI for the REST API"

        # Store same content in two different projects
        mid1, is_new1 = storage.store_memory(
            content, MemoryType.PROJECT, project_id="github/owner/project-a"
        )
        mid2, is_new2 = storage.store_memory(
            content, MemoryType.PROJECT, project_id="github/owner/project-b"
        )

        # Both should be new (different projects)
        assert is_new1 is True
        assert is_new2 is True
        assert mid1 != mid2

        # Verify both exist with correct project_ids
        mem1 = storage.get_memory(mid1)
        mem2 = storage.get_memory(mid2)
        assert mem1.project_id == "github/owner/project-a"
        assert mem2.project_id == "github/owner/project-b"

        storage.close()

    def test_same_project_same_content_merges(self, tmp_path):
        """Same content in same project should merge (not duplicate)."""
        settings = Settings(
            db_path=tmp_path / "same_project.db",
            project_awareness_enabled=True,
            semantic_dedup_enabled=True,
        )
        storage = Storage(settings)

        content = "This project uses FastAPI for the REST API"
        project_id = "github/owner/project-a"

        mid1, is_new1 = storage.store_memory(content, MemoryType.PROJECT, project_id=project_id)
        mid2, is_new2 = storage.store_memory(content, MemoryType.PROJECT, project_id=project_id)

        # Second should merge with first
        assert is_new1 is True
        assert is_new2 is False
        assert mid1 == mid2

        storage.close()


class TestStoreMemoryConflict:
    """Tests for store_memory conflict handling and tag merging."""

    def test_duplicate_content_increments_access_count(self, storage):
        """Storing same content twice should increment access_count."""
        id1, is_new1 = storage.store_memory("Same content", MemoryType.PROJECT)
        assert is_new1 is True
        mem1 = storage.get_memory(id1)
        initial_count = mem1.access_count

        # Store same content again
        id2, is_new2 = storage.store_memory("Same content", MemoryType.PROJECT)
        assert is_new2 is False

        # Should return same ID
        assert id1 == id2

        # Access count should be incremented
        mem2 = storage.get_memory(id2)
        assert mem2.access_count == initial_count + 1

    def test_promote_works_on_existing_memory(self, storage):
        """Promoting after store_memory conflict should work."""
        # Store once
        id1, _ = storage.store_memory("Content to promote", MemoryType.PROJECT)
        assert not storage.get_memory(id1).is_hot

        # Store again (conflict path) - is_hot param would be ignored
        id2, is_new = storage.store_memory("Content to promote", MemoryType.PROJECT)
        assert id1 == id2
        assert is_new is False

        # Explicit promote should work
        storage.promote_to_hot(id1)
        assert storage.get_memory(id1).is_hot

    def test_duplicate_content_merges_tags(self, storage):
        """Storing duplicate with new tags should merge them."""
        # Store with initial tags
        id1, _ = storage.store_memory(
            "Content with tags", MemoryType.PROJECT, tags=["tag1", "tag2"]
        )
        mem1 = storage.get_memory(id1)
        assert set(mem1.tags) == {"tag1", "tag2"}

        # Store same content with additional tags
        id2, is_new = storage.store_memory(
            "Content with tags", MemoryType.PROJECT, tags=["tag2", "tag3"]
        )
        assert id1 == id2
        assert is_new is False

        # Should have merged tags
        mem2 = storage.get_memory(id2)
        assert set(mem2.tags) == {"tag1", "tag2", "tag3"}

    def test_duplicate_preserves_original_type(self, storage):
        """Storing duplicate with different type should preserve original."""
        # Store as project type
        id1, _ = storage.store_memory("Type test content", MemoryType.PROJECT)
        mem1 = storage.get_memory(id1)
        assert mem1.memory_type == MemoryType.PROJECT

        # Try to store same content as pattern type
        id2, is_new = storage.store_memory("Type test content", MemoryType.PATTERN)
        assert id1 == id2
        assert is_new is False

        # Should still be project type (first write wins)
        mem2 = storage.get_memory(id2)
        assert mem2.memory_type == MemoryType.PROJECT

    def test_duplicate_preserves_original_source(self, storage):
        """Storing duplicate with different source should preserve original."""
        # Store as manual
        id1, _ = storage.store_memory(
            "Source test content", MemoryType.PROJECT, source=MemorySource.MANUAL
        )
        mem1 = storage.get_memory(id1)
        assert mem1.source == MemorySource.MANUAL

        # Try to store same content as mined
        id2, is_new = storage.store_memory(
            "Source test content", MemoryType.PROJECT, source=MemorySource.MINED
        )
        assert id1 == id2
        assert is_new is False

        # Should still be manual (first write wins)
        mem2 = storage.get_memory(id2)
        assert mem2.source == MemorySource.MANUAL


class TestThreadSafety:
    """Tests for MemoryMCP-x48: Concurrent access should be thread-safe."""

    def test_concurrent_writes(self, storage):
        """Multiple threads writing simultaneously should not corrupt data."""
        errors = []
        results = []

        def write_memory(n):
            try:
                mid = storage.store_memory(f"Content {n}", MemoryType.PROJECT)
                results.append(mid)
            except Exception as e:
                errors.append(e)

        # Run 20 concurrent writes
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(write_memory, i) for i in range(20)]
            for _f in as_completed(futures):
                pass  # Wait for all

        assert len(errors) == 0, f"Errors during concurrent writes: {errors}"
        # Should have created memories (some may be duplicates)
        assert len(results) == 20

    def test_concurrent_reads_and_writes(self, storage):
        """Mixed reads and writes should not cause issues."""
        # Pre-populate
        storage.store_memory("Initial content", MemoryType.PROJECT)

        errors = []

        def mixed_operations(n):
            try:
                if n % 2 == 0:
                    storage.store_memory(f"Write {n}", MemoryType.PROJECT)
                else:
                    storage.recall("content", threshold=0.1)
            except Exception as e:
                errors.append(e)

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(mixed_operations, i) for i in range(20)]
            for _f in as_completed(futures):
                pass

        assert len(errors) == 0, f"Errors during concurrent ops: {errors}"


def test_update_memory_preserves_metadata_and_graph_edges(storage):
    m1, _ = storage.store_memory("Service runs on port 8000", MemoryType.PROJECT, tags=["ops"])
    m2, _ = storage.store_memory("Health endpoint is /healthz", MemoryType.PROJECT)
    storage.update_access(m1)
    storage.promote_to_hot(m1, pin=True)
    storage.link_memories(m1, m2, RelationType.RELATES_TO)

    updated = storage.update_memory(
        m1,
        content="Service runs on port 8050",
        tags=["ops", "network"],
        category="config",
    )
    assert updated is not None
    assert updated.content == "Service runs on port 8050"
    assert set(updated.tags) == {"ops", "network"}
    assert updated.category == "config"
    assert updated.access_count == 1
    assert updated.is_hot is True
    assert updated.is_pinned is True
    assert [m.id for m, _ in storage.get_related(m1)] == [m2]


def test_secret_redaction_on_store_and_opt_out(tmp_path):
    secret_text = "Use api_key=supersecretvalue12345 for staging"
    url_with_at = "Run server at http://localhost:8000 and install @types/node"
    db_cred = "Connect to postgres://admin:s3cr3tpass@db.internal:5432/app"
    stor = Storage(Settings(db_path=tmp_path / "redact.db"))
    try:
        mid, _ = stor.store_memory(secret_text, MemoryType.PROJECT)
        stored = stor.get_memory(mid)
        assert "supersecretvalue12345" not in stored.content
        assert "[REDACTED]" in stored.content

        mid_url, _ = stor.store_memory(url_with_at, MemoryType.PROJECT)
        assert stor.get_memory(mid_url).content == url_with_at

        mid_db, _ = stor.store_memory(db_cred, MemoryType.PROJECT)
        db_stored = stor.get_memory(mid_db).content
        assert "s3cr3tpass" not in db_stored
        assert "postgres://admin:[REDACTED]@db.internal:5432/app" in db_stored
    finally:
        stor.close()

    stor_off = Storage(Settings(db_path=tmp_path / "noredact.db", redact_secrets=False))
    try:
        mid2, _ = stor_off.store_memory(secret_text, MemoryType.PROJECT)
        assert "supersecretvalue12345" in stor_off.get_memory(mid2).content
    finally:
        stor_off.close()


def test_update_memory_rejects_duplicate_content_cleanly(tmp_path, monkeypatch):
    from memory_mcp import server
    from memory_mcp.server.tools import cold_storage
    from memory_mcp.storage import ValidationError

    settings = Settings(db_path=tmp_path / "upd_dup.db", semantic_dedup_enabled=False)
    stor = Storage(settings)
    state = server.app.Runtime(stor)
    monkeypatch.setattr(server.app, "runtime", lambda: state)
    try:
        m1, _ = stor.store_memory("fact alpha unique", MemoryType.PROJECT)
        m2, _ = stor.store_memory("fact beta unique", MemoryType.PROJECT)
        with pytest.raises(ValidationError):
            stor.update_memory(m2, content="fact alpha unique")

        resp = cold_storage.update_memory(m2, content="fact alpha unique")
        assert resp["success"] is False
        assert f"#{m1}" in resp["error"]
    finally:
        stor.close()


def test_list_memories_filters_by_tag_and_category(storage):
    m1, _ = storage.store_memory(
        "Use Ruff for linting", MemoryType.PROJECT, tags=["lint"], category="convention"
    )
    storage.store_memory(
        "Use pytest for testing", MemoryType.PROJECT, tags=["test"], category="decision"
    )
    by_tag = storage.list_memories(tag="lint")
    assert [m.id for m in by_tag] == [m1]
    by_cat = storage.list_memories(category="convention")
    assert [m.id for m in by_cat] == [m1]


def test_hybrid_classify_without_provider_falls_back_cleanly():
    import numpy as np

    import memory_mcp.ml_classification as ml_mod

    vec = np.zeros(384, dtype=np.float32)
    assert ml_mod.hybrid_classify_category("TODO: add rate limiting", embedding=vec) == "todo"


def test_redact_secrets_covers_pem_and_provider_tokens():
    from memory_mcp.redaction import may_contain_secrets, redact_secrets

    # Assemble synthetic test tokens at runtime so secret scanners ignore them.
    dashes = "-" * 5
    key_label = " ".join(["RSA", "PRIVATE", "KEY"])
    openssh_label = " ".join(["OPENSSH", "PRIVATE", "KEY"])
    pem_block = "\n".join(
        [
            f"{dashes}BEGIN {key_label}{dashes}",
            "MIIEowIBAAKCAQEAtestpayloadline1",
            "secondlineoftestkeydata==",
            f"{dashes}END {key_label}{dashes}",
        ]
    )
    pem_header_only = f"prefix {dashes}BEGIN {openssh_label}{dashes} truncated"
    anthropic_key = "".join(["sk-ant-", "api03-", "A" * 30])
    gh_fine_grained = "".join(["github_pat_", "11ABCDEFG", "_", "B" * 40])
    slack_token = "".join(["xox", "b-1234567890-abcdefghijkl"])
    gcp_key = "".join(["AIza", "Sy", "C" * 33])

    samples = [
        (pem_block, "MIIEowIBAAKCAQEAtestpayloadline1", "[PRIVATE_KEY_REDACTED]"),
        (pem_header_only, "OPENSSH PRIVATE KEY", "[PRIVATE_KEY_REDACTED]"),
        (f"key={anthropic_key}", anthropic_key, "[ANTHROPIC_KEY_REDACTED]"),
        (f"token {gh_fine_grained}", gh_fine_grained, "[GITHUB_PAT_REDACTED]"),
        (f"slack {slack_token}", slack_token, "[SLACK_TOKEN_REDACTED]"),
        (f"gcp {gcp_key}", gcp_key, "[GCP_API_KEY_REDACTED]"),
    ]
    for raw, secret_fragment, marker in samples:
        assert may_contain_secrets(raw) is True
        redacted = redact_secrets(raw)
        assert secret_fragment not in redacted
        assert marker in redacted


def test_redact_secrets_unterminated_key_body_and_trailing_hyphen_gcp_key():
    from memory_mcp.redaction import may_contain_secrets, redact_secrets

    dashes = "-" * 5
    openssh_label = " ".join(["OPENSSH", "PRIVATE", "KEY"])
    pgp_label = " ".join(["PGP", "PRIVATE", "KEY", "BLOCK"])

    unterminated_openssh = "\n".join(
        [
            f"{dashes}BEGIN {openssh_label}{dashes}",
            "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gt",
            "ZWQyNTUxOQAAACBTestKeyPayloadLine2WithBase64Chars+/=",
            "Keep this normal note immediately after the truncated key.",
        ]
    )
    redacted_openssh = redact_secrets(unterminated_openssh)
    assert "[PRIVATE_KEY_REDACTED]" in redacted_openssh
    assert "b3BlbnNzaC1rZXktdjE" not in redacted_openssh
    assert "TestKeyPayloadLine2" not in redacted_openssh
    assert "Keep this normal note immediately after the truncated key." in redacted_openssh

    unterminated_pgp = "\n".join(
        [
            f"{dashes}BEGIN {pgp_label}{dashes}",
            "Version: GnuPG v2",
            "",
            "lQOYBGT1234567890+/=syntheticpgpbodyline1",
            "abcdef0123456789+/==syntheticpgpbodyline2",
            "=AbCd",
            "",
            "Safe trailing documentation paragraph.",
        ]
    )
    redacted_pgp = redact_secrets(unterminated_pgp)
    assert "[PRIVATE_KEY_REDACTED]" in redacted_pgp
    assert "Version: GnuPG v2" not in redacted_pgp
    assert "syntheticpgpbodyline1" not in redacted_pgp
    assert "syntheticpgpbodyline2" not in redacted_pgp
    assert "=AbCd" not in redacted_pgp
    assert "Safe trailing documentation paragraph." in redacted_pgp

    # Google API key ending with '-' must be redacted before whitespace, punctuation, and EOF
    gcp_hyphen_key = "".join(["AIza", "Sy", "D" * 32, "-"])
    assert len(gcp_hyphen_key) == 39
    for sample in (
        gcp_hyphen_key,
        f"key {gcp_hyphen_key} next",
        f"({gcp_hyphen_key})\n",
    ):
        assert may_contain_secrets(sample) is True
        redacted = redact_secrets(sample)
        assert gcp_hyphen_key not in redacted
        assert "[GCP_API_KEY_REDACTED]" in redacted

    # Longer identifier containing AIza + 36 chars should not be partially redacted
    longer_token = f"{gcp_hyphen_key}Z"
    assert redact_secrets(longer_token) == longer_token


def test_bootstrap_redacts_full_pgp_block_before_chunking(tmp_path):
    dashes = "-" * 5
    pgp_label = " ".join(["PGP", "PRIVATE", "KEY", "BLOCK"])
    doc = tmp_path / "notes.md"
    doc.write_text(
        "\n".join(
            [
                "# Deployment Notes",
                "",
                "Use staging first before production rollouts.",
                "",
                f"{dashes}BEGIN {pgp_label}{dashes}",
                "Version: GnuPG v2",
                "",
                "lQOYBGT1234567890+/=pgpsecretchunkbody1",
                "abcdef0123456789+/==pgpsecretchunkbody2",
                "=AbCd",
                f"{dashes}END {pgp_label}{dashes}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stor = Storage(Settings(db_path=tmp_path / "pgp.db"))
    try:
        result = stor.bootstrap_from_files(file_paths=[doc], root=tmp_path, promote_to_hot=False)
        assert result["files_processed"] == 1
        with stor._connection() as conn:
            rows = [r[0] for r in conn.execute("SELECT content FROM memories").fetchall()]
        combined = "\n".join(rows)
        assert "pgpsecretchunkbody1" not in combined
        assert "pgpsecretchunkbody2" not in combined
        assert "Version: GnuPG v2" not in combined
        assert "staging first" in combined
    finally:
        stor.close()


def test_storage_restricts_posix_permissions(tmp_path, monkeypatch):
    import os
    import stat
    from pathlib import Path

    if os.name != "posix":
        pytest.skip("POSIX file mode check only applies on POSIX")

    # 1. Newly created directory gets 0o700 and DB file gets 0o600
    data_dir = tmp_path / "restricted_dir"
    db_path = data_dir / "memory.db"
    stor = Storage(Settings(db_path=db_path))
    try:
        stor.store_memory("private note", MemoryType.PROJECT)
        assert stat.S_IMODE(data_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    finally:
        stor.close()

    # 2. Existing working directory with relative db_path='memory.db' must NOT be chmodded to 0o700
    work_dir = tmp_path / "shared_workspace"
    work_dir.mkdir(mode=0o755)
    os.chmod(work_dir, 0o755)
    monkeypatch.chdir(work_dir)
    rel_stor = Storage(Settings(db_path=Path("memory.db")))
    try:
        rel_stor.store_memory("workspace note", MemoryType.PROJECT)
        assert stat.S_IMODE(work_dir.stat().st_mode) == 0o755
        assert stat.S_IMODE((work_dir / "memory.db").stat().st_mode) == 0o600
    finally:
        rel_stor.close()

    # 3. Dedicated default ~/.memory-mcp directory IS tightened to 0o700 even if pre-existing
    fake_home = tmp_path / "fake_home"
    default_dir = fake_home / ".memory-mcp"
    default_dir.mkdir(parents=True)
    os.chmod(default_dir, 0o755)
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)
    def_stor = Storage(Settings(db_path=default_dir / "memory.db"))
    try:
        def_stor.store_memory("default dir note", MemoryType.PROJECT)
        assert stat.S_IMODE(default_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((default_dir / "memory.db").stat().st_mode) == 0o600
    finally:
        def_stor.close()
