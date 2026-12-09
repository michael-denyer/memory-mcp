"""Tests for the dashboard FastAPI application."""

import re

import pytest
from fastapi.testclient import TestClient

from memory_mcp.config import Settings
from memory_mcp.dashboard import run_dashboard
from memory_mcp.dashboard.app import create_app, get_projects
from memory_mcp.storage import MemoryType, Storage


@pytest.fixture
def dashboard_storage(tmp_path):
    """Create a storage instance for dashboard testing."""
    settings = Settings(db_path=tmp_path / "test.db", semantic_dedup_enabled=False)
    storage = Storage(settings)
    yield storage
    storage.close()


@pytest.fixture
def client(dashboard_storage):
    with TestClient(
        create_app(dashboard_storage), base_url="http://localhost", client=("127.0.0.1", 5000)
    ) as http:
        yield http


def test_memories_page_loads(client, dashboard_storage):
    """Test that the memories page loads successfully."""
    response = client.get("/memories")
    assert response.status_code == 200
    assert b"Memory Browser" in response.content


def test_memories_page_includes_project_filter(client, dashboard_storage):
    """Test that the memories page includes project filter dropdown."""
    # Create memories with different projects
    dashboard_storage.store_memory("Project A memory", MemoryType.PROJECT, project_id="project-a")
    dashboard_storage.store_memory("Project B memory", MemoryType.PROJECT, project_id="project-b")

    response = client.get("/memories")
    assert response.status_code == 200
    # Check for project filter select element
    assert b'name="project_filter"' in response.content
    assert b"All projects" in response.content


def test_memories_api_search_with_project_filter(client, dashboard_storage):
    """Test API search endpoint with project filter."""
    # Create memories with different projects
    dashboard_storage.store_memory("Project A memory", MemoryType.PROJECT, project_id="project-a")
    dashboard_storage.store_memory("Project B memory", MemoryType.PROJECT, project_id="project-b")
    dashboard_storage.store_memory("Global memory", MemoryType.PROJECT)

    # Search without filter - should return all
    response = client.get("/api/memories/search")
    assert response.status_code == 200

    # Search with project filter
    response = client.get("/api/memories/search?project_filter=project-a")
    assert response.status_code == 200
    # Should include Project A and Global, but not Project B
    assert b"Project A memory" in response.content
    assert b"Global memory" in response.content
    assert b"Project B memory" not in response.content


def test_get_projects_returns_distinct_projects(dashboard_storage):
    """Test get_projects helper returns distinct project ids and paths."""
    # Create memories with different projects
    dashboard_storage.store_memory("Memory 1", MemoryType.PROJECT, project_id="github/owner/repo")
    dashboard_storage.store_memory("Memory 2", MemoryType.PROJECT, project_id="/Users/test/project")

    # Create session with project_path
    dashboard_storage.create_or_get_session("test-session", project_path="/another/path")

    projects = get_projects(dashboard_storage)

    # Should have all three projects
    project_ids = {p["id"] for p in projects}
    assert "github/owner/repo" in project_ids
    assert "/Users/test/project" in project_ids
    assert "/another/path" in project_ids

    # Check labels are shortened appropriately
    labels = {p["label"]: p["id"] for p in projects}
    assert "owner/repo" in labels  # GitHub format shortened
    assert "project" in labels  # Absolute path shows last component


def test_pagination_preserves_project_filter(client, dashboard_storage):
    """Pagination buttons must carry the project filter in hx-include."""
    for i in range(3):
        dashboard_storage.store_memory(
            f"Project A memory {i}", MemoryType.PROJECT, project_id="project-a"
        )

    # limit=2 over 3 rows -> 2 pages, so the Next button renders.
    response = client.get("/api/memories/search?project_filter=project-a&limit=2")
    assert response.status_code == 200
    assert "Page 1 of 2" in response.text
    assert "[name='project_filter']" in response.text


class TestInjectionResources:
    """Injection page reflects the resource values the server actually logs."""

    def _seed(self, storage, resource, n=1):
        for i in range(n):
            mid, _ = storage.store_memory(f"{resource} mem {i}", MemoryType.PROJECT)
            storage.log_injection(mid, resource)

    def test_stats_group_by_actual_resource(self, dashboard_storage):

        self._seed(dashboard_storage, "hot-cache", 2)
        self._seed(dashboard_storage, "recall", 3)

        stats = dashboard_storage.get_injection_overview()
        assert stats["by_resource"] == {"hot-cache": 2, "recall": 3}

    def test_recall_badge_renders_recall(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("badge content", MemoryType.PROJECT)
        dashboard_storage.log_injection(mid, "recall")

        html = client.get("/api/injections").text
        assert "recall" in html

    def test_pagination_total_pages_reflects_real_count(self, client, dashboard_storage):
        # Exactly `limit` rows -> a real COUNT yields 1 page; the old guess (limit*2)
        # produced a phantom second page.
        self._seed(dashboard_storage, "recall", 2)
        assert "Page 1 of" not in client.get("/api/injections?limit=2").text

        # One more row tips it to a genuine second page.
        self._seed(dashboard_storage, "recall", 1)
        assert "Page 1 of 2" in client.get("/api/injections?limit=2").text


class TestCrossSessionPatterns:
    """Cross-session patterns are derived from injection history."""

    def test_storage_uses_injection_history(self, dashboard_storage):
        s = dashboard_storage
        shared, _ = s.store_memory("shared across sessions", MemoryType.PROJECT)
        solo, _ = s.store_memory("only one session", MemoryType.PROJECT)
        s.create_or_get_session("sess-1")
        s.create_or_get_session("sess-2")
        s.log_injections_batch([shared], "hot-cache", session_id="sess-1")
        s.log_injections_batch([shared], "hot-cache", session_id="sess-2")
        s.log_injections_batch([solo], "hot-cache", session_id="sess-1")

        patterns = s.get_cross_session_patterns(min_sessions=2)
        by_id = {p["id"]: p for p in patterns}
        assert by_id[shared]["session_count"] == 2
        assert solo not in by_id  # single-session memory is excluded

    def test_sessions_page_renders_cross_patterns(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("cross session content xyz", MemoryType.PROJECT)
        dashboard_storage.log_injections_batch([mid], "hot-cache", session_id="sess-a")
        dashboard_storage.log_injections_batch([mid], "hot-cache", session_id="sess-b")

        html = client.get("/sessions").text
        assert "Cross-Session Patterns" in html
        assert "cross session content xyz" in html


class TestHotCacheRefresh:
    """Both hot-cache lists expose refreshable partial endpoints."""

    def test_promoted_partial_contains_promoted_memory(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("promoted partial content", MemoryType.PROJECT)
        dashboard_storage.promote_to_hot(mid)
        resp = client.get("/api/promoted")
        assert resp.status_code == 200
        assert "promoted partial content" in resp.text

    def test_hot_cache_items_partial_contains_memory(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("session aware content", MemoryType.PROJECT)
        dashboard_storage.promote_to_hot(mid)
        resp = client.get("/api/hot-cache/items")
        assert resp.status_code == 200
        assert "session aware content" in resp.text

    def test_promoted_partial_shows_pinned_badge(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("pinned memory content", MemoryType.PROJECT)
        dashboard_storage.promote_to_hot(mid, pin=True)
        resp = client.get("/api/promoted")
        assert resp.status_code == 200
        assert "pinned" in resp.text

    def test_hot_cache_page_renders_pinned_badge_on_initial_load(self, client, dashboard_storage):
        # Initial render must use memory.is_pinned (not the empty pinned_ids),
        # so the pin badge survives a page load, matching the refresh partial.
        mid, _ = dashboard_storage.store_memory("initial pinned content", MemoryType.PROJECT)
        dashboard_storage.promote_to_hot(mid, pin=True)
        resp = client.get("/hot-cache")
        assert resp.status_code == 200
        assert "initial pinned content" in resp.text
        assert "pinned" in resp.text


class TestMemoryDetail:
    """Expandable memory-detail row endpoint."""

    def test_detail_shows_full_content_and_relationship(self, client, dashboard_storage):
        from memory_mcp.models import RelationType

        long_content = "detailed memory body " + "x" * 300
        a, _ = dashboard_storage.store_memory(long_content, MemoryType.PROJECT)
        b, _ = dashboard_storage.store_memory("the linked neighbour memory", MemoryType.REFERENCE)
        dashboard_storage.link_memories(a, b, RelationType.RELATES_TO)

        resp = client.get(f"/api/memories/{a}/detail")
        assert resp.status_code == 200
        assert "x" * 300 in resp.text  # full content, not the row's truncated view
        assert "the linked neighbour memory" in resp.text  # outgoing relationship snippet
        assert "relates_to" in resp.text

    def test_detail_unknown_id_returns_empty_200(self, client, dashboard_storage):
        resp = client.get("/api/memories/999999/detail")
        assert resp.status_code == 200
        assert resp.text == ""


class TestKnowledgeGraph:
    """Graph page legend and graph data API."""

    def test_graph_page_has_full_node_and_edge_legend(self, client, dashboard_storage):
        resp = client.get("/graph")
        assert resp.status_code == 200
        assert "conversation" in resp.text  # legend now covers all five node types
        assert "episodic" in resp.text
        assert 'id="edge-legend"' in resp.text

    def test_graph_page_stats_show_linked_memory_count(self, client, dashboard_storage):
        from memory_mcp.models import RelationType

        a, _ = dashboard_storage.store_memory("stats node a", MemoryType.PROJECT)
        b, _ = dashboard_storage.store_memory("stats node b", MemoryType.REFERENCE)
        dashboard_storage.link_memories(a, b, RelationType.DEPENDS_ON)

        resp = client.get("/graph")
        assert resp.status_code == 200
        card = re.search(r"Connected Memories</p>\s*<p[^>]*>(\d+)</p>", resp.text)
        assert card is not None
        assert card.group(1) == "2"

    def test_api_graph_returns_nodes_and_edges(self, client, dashboard_storage):
        from memory_mcp.models import RelationType

        a, _ = dashboard_storage.store_memory("graph node a", MemoryType.PROJECT)
        b, _ = dashboard_storage.store_memory("graph node b", MemoryType.REFERENCE)
        dashboard_storage.link_memories(a, b, RelationType.DEPENDS_ON)

        data = client.get("/api/graph").json()
        ids = {n["id"] for n in data["nodes"]}
        assert {a, b} <= ids
        assert any(
            e["from"] == a and e["to"] == b and e["type"] == "depends_on" for e in data["edges"]
        )


class TestStaticAssets:
    """The dashboard serves its own vendored CSS/JS, no CDN."""

    def test_tailwind_css_served(self, client):
        resp = client.get("/static/tailwind.css")
        assert resp.status_code == 200
        assert "text/css" in resp.headers["content-type"]

    def test_htmx_served(self, client):
        resp = client.get("/static/htmx.min.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]

    def test_base_page_uses_vendored_assets_not_cdn(self, client):
        html = client.get("/").text
        assert "/static/tailwind.css" in html
        assert "/static/htmx.min.js" in html
        assert "cdn.tailwindcss.com" not in html


class TestInjectionsPage:
    # Storage opens its SQLite connection lazily, so on a fresh instance
    # s._conn is None until the first query runs. These requests must be the
    # first thing to touch the database.

    def test_page_loads_on_cold_storage(self, client):
        response = client.get("/injections")
        assert response.status_code == 200
        assert "Injection History" in response.text

    def test_api_partial_loads_on_cold_storage(self, client):
        # Hits _get_injections without _get_injection_stats running first,
        # so it can't rely on an earlier call having opened the connection.
        response = client.get("/api/injections")
        assert response.status_code == 200


def test_dashboard_rejects_foreign_requests_and_reports_write_failures(client, dashboard_storage):
    s = dashboard_storage
    s.settings.promoted_max_items = 1
    s.store_memory("one", MemoryType.PROJECT)
    s.store_memory("two", MemoryType.PROJECT)
    s.promote_to_hot(1, pin=True)
    url = "/api/hot-cache/1/demote"
    assert client.get("/memories", headers={"Host": "elsewhere.invalid"}).status_code == 400
    assert client.post(url).status_code == 403
    headers = {"HX-Request": "true", "Origin": "https://elsewhere.invalid"}
    assert client.post(url, headers=headers).status_code == 403
    assert s.get_memory(1).is_pinned
    headers["Origin"] = "http://localhost"
    assert client.post("/api/memories/2/promote", headers=headers).status_code == 409
    assert client.delete("/api/memories/99", headers=headers).status_code == 404
    assert client.post(url, headers=headers).status_code == 200
    assert not s.get_memory(1).is_pinned


def test_search_get_leaves_constraint_cold_and_bounds_paging(client, dashboard_storage):
    s = dashboard_storage
    s.store_memory("use peer verification", MemoryType.PROJECT, category="constraint")
    assert client.get("/memories?limit=0").status_code == 422
    assert client.get("/api/memories/search?page=-1").status_code == 422
    result = client.get("/api/memories/search", params={"query": "use peer verification"})
    assert result.status_code == 200 and "peer verification" in result.text
    assert s.get_memory(1).access_count == 0
    assert not s.get_memory(1).is_hot


def test_remote_dashboard_requires_password_and_allowlisted_host(tmp_path):
    storage = Storage(
        Settings(
            db_path=tmp_path / "other",
            dashboard_hosts=["internal.invalid"],
            dashboard_password="test-only",
        )
    )
    with TestClient(create_app(storage), base_url="https://internal.invalid") as web:
        assert web.get("/memories").status_code == 401
        assert web.get("/memories", auth=("memory", "test-only")).status_code == 200
    storage.close()


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.1", "example.invalid"])
def test_dashboard_rejects_network_binds(host):
    with pytest.raises(ValueError):
        run_dashboard(host=host)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1"])
def test_dashboard_accepts_loopback(monkeypatch, host):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **opts: calls.append(opts["host"]))
    run_dashboard(host=host)
    assert calls == ["127.0.0.1" if host == "localhost" else host]


class TestDashboardHardening:
    """Dashboard search must be read-only, mutations reject cross-origin, missing IDs 404."""

    def test_search_is_read_only(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory(
            "FastAPI dashboard read-only search test", MemoryType.PROJECT
        )
        resp = client.get("/api/memories/search?query=FastAPI+dashboard+search")
        assert resp.status_code == 200
        mem = dashboard_storage.get_memory(mid)
        assert mem.access_count == 0
        assert mem.retrieved_count == 0

    def test_cross_origin_mutation_rejected(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("Protected memory", MemoryType.PROJECT)
        resp = client.delete(
            f"/api/memories/{mid}",
            headers={"Origin": "https://evil.example"},
        )
        assert resp.status_code == 403
        assert dashboard_storage.get_memory(mid) is not None

        ok = client.delete(
            f"/api/memories/{mid}",
            headers={"Origin": "http://localhost", "HX-Request": "true"},
        )
        assert ok.status_code == 200
        assert dashboard_storage.get_memory(mid) is None

    def test_missing_memory_mutations_return_404(self, client):
        assert (
            client.post("/api/hot-cache/999999/pin", headers={"HX-Request": "true"}).status_code
            == 404
        )
        assert (
            client.post("/api/hot-cache/999999/unpin", headers={"HX-Request": "true"}).status_code
            == 404
        )
        assert (
            client.post("/api/memories/999999/promote", headers={"HX-Request": "true"}).status_code
            == 404
        )

    def test_security_headers_and_no_inline_scripts(self, client, dashboard_storage):
        mid, _ = dashboard_storage.store_memory("CSP test memory", MemoryType.PROJECT)

        for path in ("/", "/memories", "/graph", f"/api/memories/{mid}/detail"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert resp.headers["x-frame-options"] == "DENY"
            assert resp.headers["x-content-type-options"] == "nosniff"
            assert resp.headers["referrer-policy"] == "no-referrer"
            assert resp.headers["cache-control"] == "no-store"
            csp = resp.headers["content-security-policy"]
            assert "default-src 'self'" in csp
            assert "script-src 'self'" in csp
            assert "frame-ancestors 'none'" in csp
            # Ensure templates have no inline <script> blocks or inline onclick handlers
            assert "<script>" not in resp.text
            assert "onclick=" not in resp.text

        for asset in ("/static/dashboard.js", "/static/overview.js", "/static/graph.js"):
            asset_resp = client.get(asset)
            assert asset_resp.status_code == 200
            assert "javascript" in asset_resp.headers["content-type"]

    def test_tailwind_config_scans_dashboard_js(self):
        from pathlib import Path

        config_path = Path(__file__).resolve().parents[1] / "scripts/tailwind.dashboard.config.js"
        config_text = config_path.read_text(encoding="utf-8")
        assert "./src/memory_mcp/dashboard/static/**/*.js" in config_text
