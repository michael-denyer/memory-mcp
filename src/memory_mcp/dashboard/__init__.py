"""Web dashboard for Memory MCP."""


def run_dashboard(
    host: str = "127.0.0.1",
    port: int = 8765,
    reload: bool = False,
) -> None:
    """Run the dashboard server.

    Args:
        host: Host to bind to.
        port: Port to bind to.
        reload: Enable auto-reload for development.
    """
    import uvicorn

    from memory_mcp.config import get_settings
    from memory_mcp.dashboard.security import LOOPBACK

    if host not in LOOPBACK:
        settings = get_settings()
        if not settings.dashboard_password or not settings.dashboard_hosts:
            raise ValueError(
                "Remote binding requires MEMORY_MCP_DASHBOARD_HOSTS and "
                "MEMORY_MCP_DASHBOARD_PASSWORD"
            )

    uvicorn.run(
        "memory_mcp.dashboard.app:app",
        access_log=False,
        host="127.0.0.1" if host == "localhost" else host,
        port=port,
        reload=reload,
        log_level="info",
    )


__all__ = ["run_dashboard"]
