"""Seeding tools: bootstrap_project."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from memory_mcp.config import find_bootstrap_files
from memory_mcp.helpers import parse_memory_type
from memory_mcp.responses import BootstrapResponse
from memory_mcp.server.app import get_storage
from memory_mcp.storage import MemoryType


def _sensitive_roots() -> tuple[Path, ...]:
    """System and credential directories that bootstrap_project must never ingest."""
    home = Path.home().resolve()
    candidates = [
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".kube",
        home / ".docker",
        home / ".config" / "gcloud",
        Path("/etc"),
        Path("/private/etc"),
        Path("/proc"),
        Path("/sys"),
    ]
    return tuple(p.resolve() for p in candidates)


def _is_root_allowed(root: Path, allowed_roots: list[str]) -> bool:
    """Check that resolved root is within cwd or an explicit allowlist and not sensitive."""
    for sensitive in _sensitive_roots():
        if root.is_relative_to(sensitive):
            return False

    bases = [Path.cwd().resolve()]
    bases.extend(Path(entry).expanduser().resolve() for entry in allowed_roots if entry)
    return any(root.is_relative_to(base) for base in bases)


def _empty_bootstrap_response(
    message: str,
    errors: list[str] | None = None,
    success: bool = True,
) -> BootstrapResponse:
    """Create a BootstrapResponse for early-exit cases (no files processed)."""
    return BootstrapResponse(
        success=success,
        message=message,
        errors=errors or [],
    )


def bootstrap_project(
    root_path: Annotated[
        str,
        Field(description="Project root directory (default: current directory)"),
    ] = ".",
    file_patterns: Annotated[
        list[str] | None,
        Field(
            description=(
                "Specific files relative to root_path to seed. If omitted, auto-detects: "
                "README.md, README, CONTRIBUTING.md, docs/README.md, ARCHITECTURE.md"
            )
        ),
    ] = None,
    promote_to_hot: Annotated[
        bool,
        Field(description="Promote bootstrapped memories to hot cache (default: false)"),
    ] = False,
    memory_type: Annotated[
        Literal["project", "pattern", "reference", "conversation", "episodic"],
        Field(description="Memory type for all content"),
    ] = "project",
    tags: Annotated[
        list[str] | None,
        Field(description="Tags to apply to all memories"),
    ] = None,
) -> BootstrapResponse:
    """Bootstrap hot cache from project documentation files.

    Scans for common project documentation files (README.md, CONTRIBUTING.md, etc.),
    parses them into memories, and optionally promotes to hot cache.

    This is ideal for quickly populating the hot cache when starting work
    on a new codebase.

    Edge cases handled gracefully:
    - Empty repo: Returns success with files_found=0 and helpful message
    - No markdown files: Returns success with message
    - File read errors: Logged in errors list, continues with other files
    - Empty files: Skipped silently
    - Binary files: Skipped with warning
    - All content already exists: Returns memories_skipped count
    """
    storage = get_storage()

    root = Path(root_path).expanduser().resolve()

    if not _is_root_allowed(root, storage.settings.allowed_roots):
        return _empty_bootstrap_response(
            "Root path is outside allowed directories.",
            errors=[f"Root path not allowed: {root_path}"],
            success=False,
        )

    if not root.exists():
        return _empty_bootstrap_response(
            "Root path does not exist.",
            errors=[f"Root path not found: {root_path}"],
        )

    if not root.is_dir():
        return _empty_bootstrap_response(
            "Root path is not a directory.",
            errors=[f"Not a directory: {root_path}"],
        )

    # Determine files to process (reject paths escaping root_path)
    if file_patterns:
        file_paths = []
        rejected: list[str] = []
        for pattern in file_patterns:
            candidate = root / pattern
            if ".." in candidate.parts or not candidate.is_relative_to(root):
                rejected.append(f"Path outside root_path rejected: {pattern}")
                continue
            file_paths.append(candidate)
        if rejected and not file_paths:
            return _empty_bootstrap_response(
                "All provided file_patterns escaped root_path.",
                errors=rejected,
                success=False,
            )
    else:
        rejected = []
        file_paths = find_bootstrap_files(root)

    if not file_paths:
        return _empty_bootstrap_response(
            "No documentation files found. Create README.md or ARCHITECTURE.md to bootstrap."
        )

    # Validate memory type
    mem_type = parse_memory_type(memory_type)
    if mem_type is None:
        return _empty_bootstrap_response(
            "Invalid memory type specified.",
            errors=[f"Invalid memory_type. Use: {[t.value for t in MemoryType]}"],
            success=False,
        )

    result = storage.bootstrap_from_files(
        file_paths=file_paths,
        root=root,
        memory_type=mem_type,
        promote_to_hot=promote_to_hot,
        tags=tags,
    )
    if rejected:
        result["errors"] = [*rejected, *result.get("errors", [])]

    return BootstrapResponse(**result)
