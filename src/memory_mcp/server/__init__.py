"""Construct a memory server without configuring logging or opening a database on import."""

from contextlib import asynccontextmanager

from fastmcp import FastMCP

from memory_mcp.config import get_settings
from memory_mcp.logging import configure_logging
from memory_mcp.server import app
from memory_mcp.server.tools import (
    cold_storage,
    hot_cache,
    maintenance,
    relationships,
    retrieval,
    seeding,
    sessions,
)
from memory_mcp.storage import Storage


def create_server(storage: Storage | None = None) -> FastMCP:
    """Create an isolated server. The caller owns any injected storage."""

    @asynccontextmanager
    async def lifespan(server: FastMCP):
        repository = storage if storage is not None else Storage(get_settings())
        try:
            yield {"memory": app.Runtime(repository)}
        finally:
            if storage is None:
                repository.close()

    server = FastMCP("memory-mcp", lifespan=lifespan)
    server.tool(cold_storage.forget)
    server.tool(cold_storage.list_memories)
    server.tool(cold_storage.memory_stats)
    server.tool(cold_storage.recall)
    server.tool(cold_storage.remember)
    server.tool(cold_storage.update_memory)
    server.tool(hot_cache.demote)
    server.tool(hot_cache.hot_cache_status)
    server.tool(hot_cache.pin)
    server.tool(hot_cache.promote)
    server.tool(hot_cache.unpin)
    server.tool(maintenance.db_maintenance)
    server.tool(relationships.get_related_memories)
    server.tool(relationships.link_memories)
    server.tool(retrieval.mark_memory_used)
    server.tool(seeding.bootstrap_project)
    server.tool(sessions.end_session)
    server.resource("memory://promoted-memories")(app.promoted_memories_resource)
    server.resource("memory://hot-cache")(app.hot_cache_resource)
    server.resource("memory://project-context")(app.project_context_resource)
    return server


mcp = create_server()


def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    mcp.run()
