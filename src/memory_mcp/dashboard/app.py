"""FastAPI application for the Memory MCP dashboard."""

from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import fastmcp
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from memory_mcp import __version__
from memory_mcp.config import get_settings
from memory_mcp.storage import MemoryType, Storage

TEMPLATE_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"
templates = Jinja2Templates(directory=TEMPLATE_DIR)

storage: Storage | None = None

_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_ALLOWED_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage storage lifecycle."""
    global storage
    settings = get_settings()
    storage = Storage(settings)
    yield
    if storage:
        storage.close()


app = FastAPI(
    title="Memory MCP Dashboard",
    description="Web dashboard for Memory MCP",
    lifespan=lifespan,
)


@app.middleware("http")
async def verify_same_origin_for_mutations(request: Request, call_next):
    """Block cross-origin state-changing requests to the loopback dashboard."""
    if request.method in _MUTATING_METHODS:
        source_header = request.headers.get("origin") or request.headers.get("referer")
        if source_header:
            parsed = urlparse(source_header)
            host = (parsed.hostname or "").lower()
            request_host = (request.url.hostname or "").lower()
            port_mismatch = (
                parsed.port is not None
                and request.url.port is not None
                and parsed.port != request.url.port
            )
            if (
                host not in _ALLOWED_LOOPBACK_HOSTS
                or (request_host and host != request_host)
                or port_mismatch
            ):
                return JSONResponse(
                    {"detail": "Cross-origin mutating request rejected"},
                    status_code=403,
                )
    return await call_next(request)


# Serve vendored assets (compiled Tailwind CSS, htmx) so the dashboard works
# fully offline with no CDN dependency.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_storage() -> Storage:
    """Get the storage instance."""
    if storage is None:
        raise RuntimeError("Storage not initialized")
    return storage


def get_projects() -> list[dict]:
    """Get distinct projects from memories and sessions for filtering."""
    s = get_storage()
    result = []
    for project in s.get_distinct_projects():
        label = project
        if "/" in project:
            parts = project.split("/")
            if parts[0] == "" and len(parts) > 1:
                label = parts[-1]
            elif parts[0] == "github" and len(parts) >= 3:
                label = "/".join(parts[1:])
            else:
                label = parts[-1]
        result.append({"id": project, "label": label})
    return result


def format_bytes(size: int | float) -> str:
    """Format bytes to human readable string."""
    size_f = float(size)
    for unit in ["B", "KB", "MB", "GB"]:
        if size_f < 1024:
            return f"{size_f:.1f} {unit}"
        size_f /= 1024
    return f"{size_f:.1f} TB"


TYPE_COLORS = {
    "project": ("blue", "bg-blue-500/20 text-blue-400 border-blue-500/30"),
    "pattern": ("purple", "bg-purple-500/20 text-purple-400 border-purple-500/30"),
    "reference": ("green", "bg-green-500/20 text-green-400 border-green-500/30"),
    "conversation": ("yellow", "bg-yellow-500/20 text-yellow-400 border-yellow-500/30"),
    "episodic": ("gray", "bg-gray-500/20 text-gray-400 border-gray-500/30"),
}


def get_type_value(memory_type: MemoryType | str) -> str:
    """Extract string value from MemoryType enum or pass through string."""
    if hasattr(memory_type, "value"):
        return memory_type.value
    return str(memory_type)


def get_type_badge_class(memory_type: MemoryType | str) -> str:
    """Get Tailwind classes for a memory type badge."""
    type_str = get_type_value(memory_type)
    return TYPE_COLORS.get(type_str, TYPE_COLORS["project"])[1]


templates.env.globals["get_type_badge_class"] = get_type_badge_class
templates.env.globals["format_bytes"] = format_bytes
templates.env.globals["version"] = __version__
templates.env.globals["mcp_version"] = fastmcp.__version__
templates.env.filters["type_value"] = get_type_value


def _parse_memory_type(type_str: str | None) -> MemoryType | None:
    """Parse a string to MemoryType enum or None."""
    if not type_str:
        return None
    try:
        return MemoryType(type_str)
    except ValueError:
        return None


def _get_injection_stats(s: Storage) -> dict:
    """Delegate to Storage.get_injection_overview for backwards compatibility."""
    return s.get_injection_overview()


# ============================================================================
# HTML Pages
# ============================================================================


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Overview page with stats cards."""
    s = get_storage()
    stats = s.get_stats()
    hot_stats = s.get_hot_cache_stats()
    db_size = s.db_path.stat().st_size if s.db_path.exists() else 0

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "stats": stats,
            "hot_stats": hot_stats,
            "db_size": db_size,
            "active_page": "overview",
        },
    )


@app.get("/hot-cache", response_class=HTMLResponse)
def hot_cache_page(request: Request) -> HTMLResponse:
    """Hot cache management page."""
    s = get_storage()
    promoted_memories = s.get_promoted_memories()
    promoted_stats = s.get_promoted_stats()
    hot_cache = s.get_hot_cache()

    return templates.TemplateResponse(
        request,
        "hot_cache.html",
        {
            "promoted_memories": promoted_memories,
            "promoted_stats": promoted_stats,
            "hot_cache": hot_cache,
            "hot_cache_enabled": s.settings.hot_cache_enabled,
            "promoted_resource_enabled": s.settings.promoted_resource_enabled,
            "active_page": "hot_cache",
        },
    )


@app.get("/memories", response_class=HTMLResponse)
def memories_page(
    request: Request,
    type_filter: str | None = None,
    project_filter: str | None = None,
    page: int = 1,
    limit: int = 20,
) -> HTMLResponse:
    """Memory browser page."""
    s = get_storage()
    offset = (page - 1) * limit
    mem_type = _parse_memory_type(type_filter)
    memories = s.list_memories(
        limit=limit, offset=offset, memory_type=mem_type, project_id=project_filter
    )
    total = s.count_memories(memory_type=mem_type, project_id=project_filter)
    total_pages = max(1, (total + limit - 1) // limit)
    projects = get_projects()

    return templates.TemplateResponse(
        request,
        "memories.html",
        {
            "memories": memories,
            "type_filter": type_filter,
            "project_filter": project_filter,
            "projects": projects,
            "page": page,
            "limit": limit,
            "total": total,
            "total_pages": total_pages,
            "active_page": "memories",
        },
    )


# ============================================================================
# HTMX API Endpoints
# ============================================================================


@app.get("/api/stats", response_class=HTMLResponse)
def api_stats(request: Request) -> HTMLResponse:
    """Return stats cards partial for HTMX polling."""
    s = get_storage()
    stats = s.get_stats()
    hot_stats = s.get_hot_cache_stats()
    db_size = s.db_path.stat().st_size if s.db_path.exists() else 0

    return templates.TemplateResponse(
        request,
        "partials/stats_cards.html",
        {
            "stats": stats,
            "hot_stats": hot_stats,
            "db_size": db_size,
        },
    )


@app.post("/api/hot-cache/{memory_id}/demote", response_class=HTMLResponse)
def api_demote(memory_id: int, request: Request) -> HTMLResponse:
    """Demote a memory from hot cache."""
    s = get_storage()
    s.demote_from_hot(memory_id)
    return HTMLResponse(content="")


@app.post("/api/hot-cache/{memory_id}/pin", response_class=HTMLResponse)
def api_pin(memory_id: int, request: Request) -> HTMLResponse:
    """Pin a memory in hot cache."""
    s = get_storage()
    s.pin_memory(memory_id)
    memory = s.get_memory(memory_id)
    if memory is None:
        return HTMLResponse(content="", status_code=404)
    return templates.TemplateResponse(
        request,
        "partials/hot_item.html",
        {"memory": memory, "is_pinned": True},
    )


@app.post("/api/hot-cache/{memory_id}/unpin", response_class=HTMLResponse)
def api_unpin(memory_id: int, request: Request) -> HTMLResponse:
    """Unpin a memory in hot cache."""
    s = get_storage()
    s.unpin_memory(memory_id)
    memory = s.get_memory(memory_id)
    if memory is None:
        return HTMLResponse(content="", status_code=404)
    return templates.TemplateResponse(
        request,
        "partials/hot_item.html",
        {"memory": memory, "is_pinned": False},
    )


@app.get("/api/memories/search", response_class=HTMLResponse)
def api_search(
    request: Request,
    query: str = "",
    type_filter: str | None = None,
    project_filter: str | None = None,
    page: int = 1,
    limit: int = 20,
) -> HTMLResponse:
    """Search memories without mutating access stats and return table partial."""
    s = get_storage()
    offset = (page - 1) * limit
    mem_type = _parse_memory_type(type_filter)

    if query.strip():
        mem_types = [mem_type] if mem_type else None
        results = s.recall(
            query,
            limit=limit,
            memory_types=mem_types,
            project_id=project_filter,
            read_only=True,
        )
        memories = results.memories
        total = len(memories)
    else:
        memories = s.list_memories(
            limit=limit, offset=offset, memory_type=mem_type, project_id=project_filter
        )
        total = s.count_memories(memory_type=mem_type, project_id=project_filter)

    total_pages = max(1, (total + limit - 1) // limit)

    return templates.TemplateResponse(
        request,
        "partials/memory_table.html",
        {
            "memories": memories,
            "query": query,
            "type_filter": type_filter,
            "project_filter": project_filter,
            "page": page,
            "limit": limit,
            "total": total,
            "total_pages": total_pages,
        },
    )


@app.post("/api/memories/{memory_id}/promote", response_class=HTMLResponse)
def api_promote(memory_id: int, request: Request) -> HTMLResponse:
    """Promote a memory to hot cache."""
    s = get_storage()
    s.promote_to_hot(memory_id)
    memory = s.get_memory(memory_id)
    if memory is None:
        return HTMLResponse(content="", status_code=404)
    return templates.TemplateResponse(
        request,
        "partials/memory_row.html",
        {"memory": memory, "is_hot": True},
    )


@app.delete("/api/memories/{memory_id}", response_class=HTMLResponse)
def api_delete(memory_id: int, request: Request) -> HTMLResponse:
    """Delete a memory."""
    s = get_storage()
    s.delete_memory(memory_id)
    return HTMLResponse(content="")


@app.get("/api/memories/{memory_id}/detail", response_class=HTMLResponse)
def api_memory_detail(memory_id: int, request: Request) -> HTMLResponse:
    """Return an expandable detail cell for a memory row."""
    s = get_storage()
    memory = s.get_memory(memory_id)
    if memory is None:
        return HTMLResponse(content="")
    relationships_out, relationships_in = s.get_memory_relationships_summary(memory_id)
    return templates.TemplateResponse(
        request,
        "partials/memory_detail.html",
        {
            "memory": memory,
            "relationships_out": relationships_out,
            "relationships_in": relationships_in,
        },
    )


@app.get("/api/promoted", response_class=HTMLResponse)
def api_promoted_list(request: Request) -> HTMLResponse:
    """Return the promoted-memories list partial (refreshable via HTMX)."""
    s = get_storage()
    return templates.TemplateResponse(
        request,
        "partials/hot_list.html",
        {"memories": s.get_promoted_memories()},
    )


@app.get("/api/hot-cache/items", response_class=HTMLResponse)
def api_hot_cache_items(request: Request) -> HTMLResponse:
    """Return the session-aware hot-cache list partial (refreshable via HTMX)."""
    s = get_storage()
    return templates.TemplateResponse(
        request,
        "partials/hot_cache_list.html",
        {"hot_cache": s.get_hot_cache()},
    )


# ============================================================================
# Injection History Page and API
# ============================================================================


@app.get("/injections", response_class=HTMLResponse)
def injections_page(
    request: Request,
    resource_filter: str | None = None,
    days: int = 7,
) -> HTMLResponse:
    """Injection history page."""
    s = get_storage()
    injection_stats = s.get_injection_overview()
    limit = 50
    injections = s.list_injections(days=days, resource=resource_filter, limit=limit)
    total = s.count_injections(days=days, resource=resource_filter)
    total_pages = max(1, (total + limit - 1) // limit)

    return templates.TemplateResponse(
        request,
        "injections.html",
        {
            "injection_stats": injection_stats,
            "injections": injections,
            "resource_filter": resource_filter,
            "resources": sorted(injection_stats["by_resource"].keys()),
            "days": days,
            "page": 1,
            "total_pages": total_pages,
            "active_page": "injections",
        },
    )


@app.get("/api/injections", response_class=HTMLResponse)
def api_injections(
    request: Request,
    resource_filter: str | None = None,
    days: int = 7,
    page: int = 1,
    limit: int = 50,
) -> HTMLResponse:
    """Return injections table partial."""
    s = get_storage()
    offset = (page - 1) * limit
    injections = s.list_injections(days=days, resource=resource_filter, limit=limit, offset=offset)
    total = s.count_injections(days=days, resource=resource_filter)
    total_pages = max(1, (total + limit - 1) // limit)

    return templates.TemplateResponse(
        request,
        "partials/injection_table.html",
        {
            "injections": injections,
            "page": page,
            "total_pages": total_pages,
        },
    )


# ============================================================================
# Sessions Page and API
# ============================================================================


@app.get("/sessions", response_class=HTMLResponse)
def sessions_page(request: Request) -> HTMLResponse:
    """Sessions list page."""
    s = get_storage()
    sessions = s.list_sessions_summary()
    cross_patterns = s.get_cross_session_patterns(min_sessions=2)

    return templates.TemplateResponse(
        request,
        "sessions.html",
        {
            "sessions": sessions,
            "cross_patterns": cross_patterns,
            "active_page": "sessions",
        },
    )


@app.get("/sessions/{session_id}", response_class=HTMLResponse)
def session_detail_page(session_id: str, request: Request) -> HTMLResponse:
    """Session detail page."""
    s = get_storage()
    session = s.get_session_summary(session_id)
    if not session:
        return HTMLResponse(content="Session not found", status_code=404)

    memories = s.get_session_memory_rows(session_id)

    return templates.TemplateResponse(
        request,
        "session_detail.html",
        {
            "session": session,
            "memories": memories,
            "active_page": "sessions",
        },
    )


# ============================================================================
# Stats History API (for charts)
# ============================================================================


@app.get("/api/stats/history")
def api_stats_history(days: int = 30):
    """Get memory counts by day for time-series charts."""
    return {"days": get_storage().get_memory_history(days=days)}


# ============================================================================
# Knowledge Graph Page and API
# ============================================================================


@app.get("/graph", response_class=HTMLResponse)
def graph_page(request: Request) -> HTMLResponse:
    """Knowledge graph visualization page."""
    s = get_storage()
    stats = s.get_relationship_stats()

    return templates.TemplateResponse(
        request,
        "graph.html",
        {
            "stats": stats,
            "active_page": "graph",
        },
    )


@app.get("/api/graph")
def api_graph_data(limit: int = 100):
    """Get knowledge graph data for visualization."""
    return get_storage().get_graph_data(limit=limit)
