"""Tests for memory sessions."""

import pytest

from memory_mcp.config import Settings
from memory_mcp.storage import (
    MemoryType,
    Storage,
)


class TestSessionProvenance:
    """Tests for session/conversation provenance tracking."""

    @pytest.fixture
    def storage(self, tmp_path):
        """Create a storage instance with temp database."""
        settings = Settings(db_path=tmp_path / "test.db", semantic_dedup_enabled=False)
        stor = Storage(settings)
        yield stor
        stor.close()

    def test_create_session(self, storage):
        """create_or_get_session creates a new session."""
        session = storage.create_or_get_session(
            session_id="test-session-123",
            topic="Testing sessions",
            project_path="/path/to/project",
        )

        assert session.id == "test-session-123"
        assert session.topic == "Testing sessions"
        assert session.project_path == "/path/to/project"
        assert session.memory_count == 0
        assert session.log_count == 0

    def test_get_existing_session(self, storage):
        """create_or_get_session returns existing session."""
        storage.create_or_get_session("existing-session", topic="Original topic")

        session = storage.create_or_get_session("existing-session", topic="New topic")

        assert session.topic == "Original topic"  # Original preserved

    def test_get_session_by_id(self, storage):
        """get_session retrieves session by ID."""
        storage.create_or_get_session("session-abc", topic="Test")

        session = storage.get_session("session-abc")

        assert session is not None
        assert session.id == "session-abc"

    def test_get_session_not_found(self, storage):
        """get_session returns None for unknown session."""
        session = storage.get_session("nonexistent")
        assert session is None

    def test_store_memory_with_session(self, storage):
        """store_memory associates memory with session."""
        storage.create_or_get_session("mem-session", project_path="/test")

        mid, _ = storage.store_memory(
            "Test memory content",
            MemoryType.PROJECT,
            session_id="mem-session",
        )

        memory = storage.get_memory(mid)
        assert memory is not None
        assert memory.session_id == "mem-session"

    def test_session_memory_count_increments(self, storage):
        """Storing memory increments session memory count."""
        storage.create_or_get_session("count-session")

        storage.store_memory("Memory 1", MemoryType.PROJECT, session_id="count-session")
        storage.store_memory("Memory 2", MemoryType.PROJECT, session_id="count-session")

        session = storage.get_session("count-session")
        assert session.memory_count == 2

    def test_get_session_memories(self, storage):
        """get_session_memories returns memories from session."""
        storage.create_or_get_session("filter-session")
        storage.create_or_get_session("other-session")

        storage.store_memory("Memory A", MemoryType.PROJECT, session_id="filter-session")
        storage.store_memory("Memory B", MemoryType.PROJECT, session_id="filter-session")
        storage.store_memory("Memory C", MemoryType.PROJECT, session_id="other-session")

        memories = storage.get_session_memories("filter-session")

        assert len(memories) == 2
        contents = {m.content for m in memories}
        assert "Memory A" in contents
        assert "Memory B" in contents
        assert "Memory C" not in contents

    def test_store_memory_creates_session_with_project_path(self, storage):
        """store_memory with unknown session_id creates session with project_path.

        Regression test: _update_session_activity was creating sessions with
        NULL project_path when store_memory was called before create_or_get_session.
        """
        # Store memory with a session that doesn't exist yet
        storage.store_memory(
            "Test memory for new session",
            MemoryType.PROJECT,
            session_id="auto-created-session",
        )

        # Verify session was created with project_path set (from cwd)
        session = storage.get_session("auto-created-session")
        assert session is not None
        assert session.project_path is not None
        assert len(session.project_path) > 0

    def test_update_session_activity_preserves_existing_project_path(self, storage):
        """_update_session_activity preserves existing project_path on update.

        When a session is created via create_or_get_session with a specific
        project_path, subsequent calls to _update_session_activity should
        not overwrite it (uses COALESCE to preserve existing values).
        """
        # Create session with explicit project_path
        storage.create_or_get_session("explicit-path-session", project_path="/custom/project")

        # Store memory which triggers _update_session_activity
        storage.store_memory(
            "Memory to trigger update",
            MemoryType.PROJECT,
            session_id="explicit-path-session",
        )

        # Verify original project_path is preserved
        session = storage.get_session("explicit-path-session")
        assert session is not None
        assert session.project_path == "/custom/project"

    def test_sessions_table_created(self, storage):
        """sessions table should exist in schema."""
        with storage._connection() as conn:
            result = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='sessions'"
            ).fetchone()
            assert result is not None

    def test_memory_session_id_column_exists(self, storage):
        """session_id column should exist in memories table."""
        with storage._connection() as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
            assert "session_id" in columns


class TestBootstrap:
    """Tests for bootstrap_from_files functionality."""

    @pytest.fixture
    def storage(self, tmp_path):
        """Create a storage instance with temp database."""
        settings = Settings(db_path=tmp_path / "test.db", semantic_dedup_enabled=False)
        stor = Storage(settings)
        yield stor
        stor.close()

    @pytest.fixture
    def project_dir(self, tmp_path):
        """Create a temp directory with sample files."""
        project = tmp_path / "project"
        project.mkdir()
        return project

    def test_bootstrap_single_file(self, storage, project_dir):
        """Bootstrap from a single README file creates memories."""
        readme = project_dir / "README.md"
        readme.write_text("# Project\n\n- Feature one\n- Feature two\n")

        result = storage.bootstrap_from_files([readme])

        assert result["success"] is True
        assert result["files_found"] == 1
        assert result["files_processed"] == 1
        assert result["memories_created"] >= 1
        assert result["hot_cache_promoted"] >= 1

    def test_bootstrap_multiple_files(self, storage, project_dir):
        """Bootstrap from multiple files processes all."""
        readme = project_dir / "README.md"
        readme.write_text("# README\n\n- Readme content\n")

        claude = project_dir / "CLAUDE.md"
        claude.write_text("# Claude\n\n- Claude instructions\n")

        result = storage.bootstrap_from_files([readme, claude])

        assert result["success"] is True
        assert result["files_found"] == 2
        assert result["files_processed"] == 2
        assert result["memories_created"] >= 2

    def test_bootstrap_empty_file_list(self, storage):
        """Bootstrap with no files returns graceful message."""
        result = storage.bootstrap_from_files([])

        assert result["success"] is True
        assert result["files_found"] == 0
        assert result["files_processed"] == 0
        assert result["memories_created"] == 0
        assert "No files provided" in result["message"]

    def test_bootstrap_file_not_found(self, storage, project_dir):
        """Bootstrap handles missing files gracefully."""
        missing = project_dir / "NONEXISTENT.md"

        result = storage.bootstrap_from_files([missing])

        assert result["success"] is True
        assert result["files_found"] == 1
        assert result["files_processed"] == 0
        assert result["memories_created"] == 0
        assert len(result["errors"]) == 1
        assert "file not found" in result["errors"][0]

    def test_bootstrap_empty_file(self, storage, project_dir):
        """Bootstrap skips empty files silently."""
        empty = project_dir / "EMPTY.md"
        empty.write_text("")

        readme = project_dir / "README.md"
        readme.write_text("# Content\n\n- Actual content\n")

        result = storage.bootstrap_from_files([empty, readme])

        assert result["success"] is True
        assert result["files_processed"] == 1  # Only README counted
        assert result["memories_created"] >= 1

    def test_bootstrap_directory_instead_of_file(self, storage, project_dir):
        """Bootstrap handles directory path gracefully."""
        subdir = project_dir / "subdir"
        subdir.mkdir()

        result = storage.bootstrap_from_files([subdir])

        assert result["success"] is True
        assert result["files_processed"] == 0
        assert len(result["errors"]) == 1
        assert "not a file" in result["errors"][0]

    def test_bootstrap_no_promote(self, storage, project_dir):
        """Bootstrap with promote_to_hot=False doesn't promote."""
        readme = project_dir / "README.md"
        readme.write_text("# Project\n\n- Some content\n")

        result = storage.bootstrap_from_files([readme], promote_to_hot=False)

        assert result["success"] is True
        assert result["memories_created"] >= 1
        assert result["hot_cache_promoted"] == 0

        # Verify not in hot cache
        hot = storage.get_hot_memories()
        assert len(hot) == 0

    def test_bootstrap_with_tags(self, storage, project_dir):
        """Bootstrap applies tags to all memories."""
        readme = project_dir / "README.md"
        readme.write_text("# Project\n\n- Tagged content\n")

        result = storage.bootstrap_from_files(
            [readme],
            tags=["bootstrap", "readme"],
        )

        assert result["success"] is True
        assert result["memories_created"] >= 1

        # Check tags were applied
        memories = storage.list_memories(limit=10)
        assert len(memories) >= 1
        for mem in memories:
            assert "bootstrap" in mem.tags
            assert "readme" in mem.tags

    def test_bootstrap_with_memory_type(self, storage, project_dir):
        """Bootstrap uses specified memory type."""
        readme = project_dir / "README.md"
        readme.write_text("# Reference\n\n- Reference content\n")

        result = storage.bootstrap_from_files(
            [readme],
            memory_type=MemoryType.REFERENCE,
        )

        assert result["success"] is True
        assert result["memories_created"] >= 1

        # Check type was applied
        memories = storage.list_memories(limit=10)
        for mem in memories:
            assert mem.memory_type == MemoryType.REFERENCE

    def test_bootstrap_deduplication(self, storage, project_dir):
        """Bootstrap skips duplicate content."""
        readme = project_dir / "README.md"
        readme.write_text("# Project\n\n- Unique content\n")

        # First bootstrap
        result1 = storage.bootstrap_from_files([readme])
        assert result1["memories_created"] >= 1

        # Second bootstrap - same content
        result2 = storage.bootstrap_from_files([readme])
        assert result2["memories_created"] == 0
        assert result2["memories_skipped"] >= 1

    def test_bootstrap_binary_file_skipped(self, storage, project_dir):
        """Bootstrap skips binary files."""
        binary = project_dir / "image.png"
        # Write some binary content with null bytes
        binary.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")

        result = storage.bootstrap_from_files([binary])

        assert result["success"] is True
        assert result["files_processed"] == 0
        assert len(result["errors"]) == 1
        assert "binary" in result["errors"][0].lower()

    def test_bootstrap_mixed_success_and_errors(self, storage, project_dir):
        """Bootstrap reports errors but continues with valid files."""
        readme = project_dir / "README.md"
        readme.write_text("# Valid\n\n- Valid content\n")

        missing = project_dir / "MISSING.md"

        result = storage.bootstrap_from_files([readme, missing])

        assert result["success"] is True
        assert result["files_found"] == 2
        assert result["files_processed"] == 1
        assert result["memories_created"] >= 1
        assert len(result["errors"]) == 1

    def test_is_binary_file_detection(self, storage, project_dir):
        from memory_mcp.import_files import is_binary

        # Text file
        text_file = project_dir / "text.txt"
        text_file.write_text("This is plain text content")
        assert is_binary(text_file.read_bytes()) is False

        # Binary file with null bytes
        binary_file = project_dir / "binary.bin"
        binary_file.write_bytes(b"\x00\x01\x02\x03\x04")
        assert is_binary(binary_file.read_bytes()) is True

        # UTF-8 with special chars (still text)
        utf8_file = project_dir / "utf8.txt"
        utf8_file.write_text("Unicode: \u00e9\u00e8\u00ea")
        assert is_binary(utf8_file.read_bytes()) is False

    def test_bootstrap_with_project_awareness(self, tmp_path, project_dir):
        """Bootstrap passes project_id when project awareness is enabled."""
        # Create storage with project awareness enabled
        settings = Settings(
            db_path=tmp_path / "test.db",
            semantic_dedup_enabled=False,
            project_awareness_enabled=True,
        )
        stor = Storage(settings)

        # Mock the project detection to return a known project_id
        readme = project_dir / "README.md"
        readme.write_text("# Project\n\n- Test content for project awareness\n")

        # Note: Without a real git repo, get_current_project_id returns None
        # This test verifies the code path doesn't error and memories are created
        result = stor.bootstrap_from_files([readme])

        assert result["success"] is True
        assert result["memories_created"] >= 1

        # Verify memories were created (project_id may be None without git repo)
        memories = stor.list_memories(limit=10)
        assert len(memories) >= 1

        stor.close()


class TestEpisodicMemory:
    """Tests for episodic memory and session end functionality."""

    def test_episodic_memory_type_exists(self):
        """EPISODIC memory type should be available."""
        assert MemoryType.EPISODIC.value == "episodic"

    def test_store_episodic_memory(self, tmp_path):
        """Can store memories with episodic type."""
        settings = Settings(
            db_path=tmp_path / "episodic.db",
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        try:
            mid, is_new = stor.store_memory(
                content="Episodic memory content",
                memory_type=MemoryType.EPISODIC,
                session_id="test-session-123",
            )
            assert is_new
            memory = stor.get_memory(mid)
            assert memory.memory_type == MemoryType.EPISODIC
            assert memory.session_id == "test-session-123"
        finally:
            stor.close()

    def test_end_session_not_found(self, tmp_path):
        """end_session returns error for unknown session."""
        settings = Settings(db_path=tmp_path / "episodic.db")
        stor = Storage(settings)
        try:
            result = stor.end_session("nonexistent-session")
            assert result["success"] is False
            assert "not found" in result["error"]
        finally:
            stor.close()

    def test_end_session_promotes_top_episodic(self, tmp_path):
        """end_session promotes top episodic memories by salience."""
        settings = Settings(
            db_path=tmp_path / "episodic.db",
            semantic_dedup_enabled=False,
            episodic_promote_top_n=2,
            episodic_promote_threshold=0.0,  # Promote all
        )
        stor = Storage(settings)
        try:
            session_id = "test-session-end"
            stor.create_or_get_session(session_id)

            # Create episodic memories with different access counts
            mid1, _ = stor.store_memory(
                content="Low value episodic",
                memory_type=MemoryType.EPISODIC,
                session_id=session_id,
            )
            mid2, _ = stor.store_memory(
                content="High value episodic",
                memory_type=MemoryType.EPISODIC,
                session_id=session_id,
            )

            # Increase salience for mid2 by accessing it multiple times
            for _ in range(5):
                stor.get_memory(mid2)

            result = stor.end_session(session_id, promote_top=True)

            assert result["success"] is True
            assert result["episodic_count"] == 2
            assert result["promoted_count"] >= 1
            assert mid2 in result["promoted_ids"]

            # Verify the higher-salience memory was promoted to PROJECT
            promoted_mem = stor.get_memory(mid2)
            assert promoted_mem.memory_type == MemoryType.PROJECT
        finally:
            stor.close()

    def test_end_session_no_promote(self, tmp_path):
        """end_session with promote_top=False keeps types unchanged."""
        settings = Settings(
            db_path=tmp_path / "episodic.db",
            semantic_dedup_enabled=False,
        )
        stor = Storage(settings)
        try:
            session_id = "test-session-nopromote"
            stor.create_or_get_session(session_id)

            mid, _ = stor.store_memory(
                content="Episodic to not promote",
                memory_type=MemoryType.EPISODIC,
                session_id=session_id,
            )

            result = stor.end_session(session_id, promote_top=False)

            assert result["success"] is True
            assert result["promoted_count"] == 0

            # Memory type unchanged
            memory = stor.get_memory(mid)
            assert memory.memory_type == MemoryType.EPISODIC
        finally:
            stor.close()


def test_bootstrap_project_rejects_path_traversal_and_defaults_no_promote(tmp_path, monkeypatch):
    from memory_mcp import server
    from memory_mcp.server.tools import seeding

    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    (project_dir / "README.md").write_text("# Demo\n\nUses FastAPI for HTTP handlers.\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP SECRET OUTSIDE REPO")

    settings = Settings(db_path=tmp_path / "boot.db")
    stor = Storage(settings)
    state = server.app.Runtime(stor)
    monkeypatch.setattr(server.app, "runtime", lambda: state)
    monkeypatch.chdir(project_dir)

    try:
        rejected = seeding.bootstrap_project(
            root_path=str(project_dir),
            file_patterns=["../outside.txt"],
        )
        assert rejected.success is False
        assert any("rejected" in e.lower() for e in rejected.errors)

        ok = seeding.bootstrap_project(root_path=str(project_dir))
        assert ok.success is True
        assert ok.memories_created >= 1
        assert ok.hot_cache_promoted == 0
    finally:
        stor.close()


def test_bootstrap_project_confines_root_path(tmp_path, monkeypatch):
    from memory_mcp import server
    from memory_mcp.server.tools import seeding

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "README.md").write_text("# Outside\n\nOutside secret documentation.\n")
    symlink_in_workspace = workspace / "link_out"
    symlink_in_workspace.symlink_to(outside)

    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir(parents=True)
    (ssh_dir / "README.md").write_text("# SSH\n\nSensitive ssh directory contents.\n")

    settings = Settings(db_path=tmp_path / "confine.db")
    stor = Storage(settings)
    state = server.app.Runtime(stor)
    monkeypatch.setattr(server.app, "runtime", lambda: state)
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    try:
        # Reject path outside cwd
        res_outside = seeding.bootstrap_project(root_path=str(outside))
        assert res_outside.success is False
        assert any("not allowed" in e.lower() for e in res_outside.errors)

        # Reject symlink inside cwd escaping outside cwd
        res_symlink = seeding.bootstrap_project(root_path=str(symlink_in_workspace))
        assert res_symlink.success is False
        assert any("not allowed" in e.lower() for e in res_symlink.errors)

        # Reject sensitive credential directory even when cwd is home
        monkeypatch.chdir(fake_home)
        res_ssh = seeding.bootstrap_project(root_path=str(ssh_dir))
        assert res_ssh.success is False
        assert any("not allowed" in e.lower() for e in res_ssh.errors)

        # Reject /etc unconditionally
        res_etc = seeding.bootstrap_project(root_path="/etc")
        assert res_etc.success is False
        assert any("not allowed" in e.lower() for e in res_etc.errors)
    finally:
        stor.close()


def test_bootstrap_project_allows_configured_allowed_roots(tmp_path, monkeypatch):
    from memory_mcp import server
    from memory_mcp.server.tools import seeding

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    extra_root = tmp_path / "extra"
    extra_root.mkdir()
    (extra_root / "README.md").write_text("# Extra\n\nAllowed external project docs.\n")

    settings = Settings(db_path=tmp_path / "allow.db", allowed_roots=[str(extra_root)])
    stor = Storage(settings)
    state = server.app.Runtime(stor)
    monkeypatch.setattr(server.app, "runtime", lambda: state)
    monkeypatch.chdir(workspace)

    try:
        res = seeding.bootstrap_project(root_path=str(extra_root))
        assert res.success is True
        assert res.memories_created >= 1
    finally:
        stor.close()


def test_bootstrap_project_blocks_sensitive_subdirectories_under_allowed_parent(
    tmp_path, monkeypatch
):
    from memory_mcp import server
    from memory_mcp.server.tools import seeding

    fake_home = tmp_path / "home"
    (fake_home / ".ssh").mkdir(parents=True)
    (fake_home / ".ssh" / "config").write_text("Host internal\n  User admin\n")
    (fake_home / ".aws").mkdir(parents=True)
    (fake_home / ".aws" / "credentials").write_text("[default]\nregion = us-east-1\n")
    (fake_home / "docs").mkdir(parents=True)
    (fake_home / "docs" / "guide.md").write_text("# Guide\n\nSafe home project guide.\n")

    settings = Settings(db_path=tmp_path / "home_parent.db", allowed_roots=[str(fake_home)])
    stor = Storage(settings)
    state = server.app.Runtime(stor)
    monkeypatch.setattr(server.app, "runtime", lambda: state)
    monkeypatch.chdir(fake_home)
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    try:
        denied_only = seeding.bootstrap_project(
            root_path=str(fake_home),
            file_patterns=[".ssh/config", ".SSH/config", ".aws/credentials"],
        )
        assert denied_only.success is False
        assert denied_only.memories_created == 0
        assert len(denied_only.errors) == 3

        mixed = seeding.bootstrap_project(
            root_path=str(fake_home),
            file_patterns=[".ssh/config", "docs/guide.md"],
        )
        assert mixed.success is True
        assert mixed.memories_created >= 1
        assert any(".ssh/config" in e for e in mixed.errors)
        stored = [stor.get_memory(mid).content for mid in range(1, mixed.memories_created + 1)]
        assert all("Host internal" not in content for content in stored)
    finally:
        stor.close()
