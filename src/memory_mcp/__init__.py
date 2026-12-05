"""Engram-inspired memory MCP server with a hook-injected hot cache and semantic recall."""

__all__ = ["__version__"]


def __getattr__(name: str) -> str:
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            ver = version("hot-memory-mcp")
        except PackageNotFoundError:
            ver = "0.0.0+dev"
        globals()["__version__"] = ver
        return ver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
