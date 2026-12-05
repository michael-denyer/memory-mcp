"""FastAPI application for the Memory MCP dashboard."""

from contextlib import asynccontextmanager
from pathlib import Path

import fastmcp
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from memory_mcp import __version__
from memory_mcp.config import get_settings
from memory_mcp.dashboard.security import check_request
from memory_mcp.storage import MemoryType, Storage
from memory_mcp.storage.dashboard import memory_page

# Template and static asset directories
TEMPLATE_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"
templates = Jinja2Templates(directory=TEMPLATE_DIR)

router = APIRouter()


def get_storage(request: Request) -> Storage:
    return request.app.state.storage


def get_projects(s: Storage) -> list[dict]:
    """Get distinct projects from memories and sessions for filtering."""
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


# Type badge colors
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


# Add template globals and filters
templates.env.globals["get_type_badge_class"] = get_type_badge_class
templates.env.globals["format_bytes"] = format_bytes
templates.env.globals["version"] = __version__
templates.env.globals["mcp_version"] = fastmcp.__version__
templates.env.filters["type_value"] = get_type_value


# ============================================================================
# HTML Pages
# ============================================================================


@router.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Overview page with stats cards."""
    s = get_storage(request)
    stats = s.get_stats()
    hot_stats = s.get_hot_cache_stats()

    # Calculate DB size
    db_path = s.db_path
    db_size = db_path.stat().st_size if db_path.exists() else 0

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


@router.get("/hot-cache", response_class=HTMLResponse)
def hot_cache_page(request: Request) -> HTMLResponse:
    """Hot cache management page."""
    s = get_storage(request)
    settings = s.settings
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
            "hot_cache_enabled": settings.hot_cache_enabled,
            "promoted_resource_enabled": settings.promoted_resource_enabled,
            "active_page": "hot_cache",
        },
    )


def _parse_memory_type(type_str: str | None) -> MemoryType | None:
    """Parse a string to MemoryType enum or None."""
    if not type_str:
        return None
    try:
        return MemoryType(type_str)
    except ValueError:
        return None


@router.get("/memories", response_class=HTMLResponse)
def memories_page(
    request: Request,
    type_filter: str | None = None,
    project_filter: str | None = None,
    page: int = Query(1, ge=1, le=1000000),
    limit: int = Query(20, ge=1, le=100),
) -> HTMLResponse:
    """Memory browser page."""
    s = get_storage(request)
    offset = (page - 1) * limit
    mem_type = _parse_memory_type(type_filter)
    memories, total = memory_page(s, "", mem_type, project_filter, limit, offset)
    total_pages = max(1, (total + limit - 1) // limit)
    projects = get_projects(s)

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


@router.get("/api/stats", response_class=HTMLResponse)
def api_stats(request: Request) -> HTMLResponse:
    """Return stats cards partial for HTMX polling."""
    s = get_storage(request)
    stats = s.get_stats()
    hot_stats = s.get_hot_cache_stats()
    db_path = s.db_path
    db_size = db_path.stat().st_size if db_path.exists() else 0

    return templates.TemplateResponse(
        request,
        "partials/stats_cards.html",
        {
            "stats": stats,
            "hot_stats": hot_stats,
            "db_size": db_size,
        },
    )


def _mutate(s: Storage, memory_id: int, action):
    with s.transaction():
        if not action(memory_id):
            if s.get_memory(memory_id) is None:
                raise HTTPException(404, "Memory no longer exists")
            raise HTTPException(409, "Check the promotion status and available cache slots")
        return s.get_memory(memory_id)


@router.post("/api/hot-cache/{memory_id}/demote", response_class=HTMLResponse)
def api_demote(memory_id: int, request: Request) -> HTMLResponse:
    """Demote a memory from hot cache."""
    s = get_storage(request)
    _mutate(s, memory_id, s.demote_from_hot)
    # Return empty response - HTMX will remove the row
    return HTMLResponse(content="")


@router.post("/api/hot-cache/{memory_id}/pin", response_class=HTMLResponse)
def api_pin(memory_id: int, request: Request) -> HTMLResponse:
    """Pin a memory in hot cache."""
    s = get_storage(request)
    memory = _mutate(s, memory_id, s.pin_memory)
    return templates.TemplateResponse(
        request,
        "partials/hot_item.html",
        {"memory": memory, "is_pinned": True},
    )


@router.post("/api/hot-cache/{memory_id}/unpin", response_class=HTMLResponse)
def api_unpin(memory_id: int, request: Request) -> HTMLResponse:
    """Unpin a memory in hot cache."""
    s = get_storage(request)
    memory = _mutate(s, memory_id, s.unpin_memory)
    return templates.TemplateResponse(
        request,
        "partials/hot_item.html",
        {"memory": memory, "is_pinned": False},
    )


@router.get("/api/memories/search", response_class=HTMLResponse)
def api_search(
    request: Request,
    query: str = Query("", max_length=10000),
    type_filter: str | None = None,
    project_filter: str | None = None,
    page: int = Query(1, ge=1, le=1000000),
    limit: int = Query(20, ge=1, le=100),
) -> HTMLResponse:
    """Search memories and return table partial."""
    s = get_storage(request)
    offset = (page - 1) * limit
    mem_type = _parse_memory_type(type_filter)

    memories, total = memory_page(s, query, mem_type, project_filter, limit, offset)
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


@router.post("/api/memories/{memory_id}/promote", response_class=HTMLResponse)
def api_promote(memory_id: int, request: Request) -> HTMLResponse:
    """Promote a memory to hot cache."""
    s = get_storage(request)
    memory = _mutate(s, memory_id, s.promote_to_hot)
    return templates.TemplateResponse(
        request,
        "partials/memory_row.html",
        {"memory": memory, "is_hot": True},
    )


@router.delete("/api/memories/{memory_id}", response_class=HTMLResponse)
def api_delete(memory_id: int, request: Request) -> HTMLResponse:
    """Delete a memory."""
    s = get_storage(request)
    _mutate(s, memory_id, s.delete_memory)
    return HTMLResponse(content="")


@router.get("/api/memories/{memory_id}/detail", response_class=HTMLResponse)
def api_memory_detail(memory_id: int, request: Request) -> HTMLResponse:
    """Return an expandable detail cell for a memory row.

    Unknown ids return an empty 200 body so an HTMX swap is a no-op.
    """
    s = get_storage(request)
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


@router.get("/api/promoted", response_class=HTMLResponse)
def api_promoted_list(request: Request) -> HTMLResponse:
    """Return the promoted-memories list partial (refreshable via HTMX)."""
    s = get_storage(request)
    return templates.TemplateResponse(
        request,
        "partials/hot_list.html",
        {"memories": s.get_promoted_memories()},
    )


@router.get("/api/hot-cache/items", response_class=HTMLResponse)
def api_hot_cache_items(request: Request) -> HTMLResponse:
    """Return the session-aware hot-cache list partial (refreshable via HTMX)."""
    s = get_storage(request)
    return templates.TemplateResponse(
        request,
        "partials/hot_cache_list.html",
        {"hot_cache": s.get_hot_cache()},
    )


# ============================================================================
# Injection History Page and API
# ============================================================================


@router.get("/injections", response_class=HTMLResponse)
def injections_page(
    request: Request,
    resource_filter: str | None = None,
    days: int = Query(7, ge=1, le=3650),
) -> HTMLResponse:
    """Injection history page."""
    s = get_storage(request)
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


@router.get("/api/injections", response_class=HTMLResponse)
def api_injections(
    request: Request,
    resource_filter: str | None = None,
    days: int = Query(7, ge=1, le=3650),
    page: int = Query(1, ge=1, le=1000000),
    limit: int = Query(50, ge=1, le=100),
) -> HTMLResponse:
    """Return injections table partial."""
    s = get_storage(request)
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


@router.get("/sessions", response_class=HTMLResponse)
def sessions_page(request: Request) -> HTMLResponse:
    """Sessions list page."""
    s = get_storage(request)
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


@router.get("/sessions/{session_id}", response_class=HTMLResponse)
def session_detail_page(session_id: str, request: Request) -> HTMLResponse:
    """Session detail page."""
    s = get_storage(request)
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


# ============================================================================
# Knowledge Graph Page and API
# ============================================================================


@router.get("/graph", response_class=HTMLResponse)
def graph_page(request: Request) -> HTMLResponse:
    """Knowledge graph visualization page."""
    s = get_storage(request)
    stats = s.get_relationship_stats()

    return templates.TemplateResponse(
        request,
        "graph.html",
        {
            "stats": stats,
            "active_page": "graph",
        },
    )


@router.get("/api/stats/history")
def api_stats_history(request: Request, days: int = Query(30, ge=1, le=3650)):
    return {"days": get_storage(request).get_memory_history(days)}


@router.get("/api/graph")
def api_graph_data(request: Request, limit: int = Query(100, ge=1, le=1000)):
    return get_storage(request).get_graph_data(limit)


def create_app(storage: Storage | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.storage = storage or Storage(get_settings())
        try:
            yield
        finally:
            if storage is None:
                app.state.storage.close()

    app = FastAPI(title="Memory MCP Dashboard", lifespan=lifespan)
    app.middleware("http")(check_request)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(router)
    return app


app = create_app()
