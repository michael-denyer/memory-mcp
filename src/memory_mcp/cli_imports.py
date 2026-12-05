"""Commands for importing existing documentation and issues."""

import json
import sys
import uuid
from pathlib import Path

import click

from memory_mcp.config import find_bootstrap_files, get_settings
from memory_mcp.logging import get_logger
from memory_mcp.project import get_current_project_id
from memory_mcp.storage import MemorySource, MemoryType, Storage

log = get_logger("cli")


@click.command("seed")
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "-t",
    "--type",
    "memory_type",
    default="project",
    type=click.Choice(["project", "pattern", "reference", "conversation"]),
    help="Memory type",
)
@click.option("--promote", is_flag=True, help="Promote all seeded memories to hot cache")
@click.pass_context
def seed(ctx: click.Context, file: str, memory_type: str, promote: bool) -> None:
    """Seed memories from a file (e.g., CLAUDE.md)."""
    from rich import get_console

    console = get_console()
    use_json = ctx.obj["json"]
    path = Path(file).expanduser().resolve()
    storage = Storage(get_settings())
    try:
        result = storage.bootstrap_from_files(
            [path], MemoryType(memory_type), promote, root=path.parent, plain=True
        )
    finally:
        storage.close()
    created = result["memories_created"]
    skipped = result["memories_skipped"]
    errors = result["errors"]
    if errors and not result["files_processed"]:
        raise click.ClickException(errors[0])

    if use_json:
        click.echo(
            json.dumps(
                {
                    "memories_created": created,
                    "memories_skipped": skipped,
                    "errors": errors,
                }
            )
        )
    else:
        console.print("[bold]Seed Results[/bold]")
        console.print(f"  Created: [green]{created}[/green] memories")
        console.print(f"  Skipped: [yellow]{skipped}[/yellow] duplicates")
        if errors:
            console.print(f"  [red]Errors: {len(errors)}[/red]")


@click.command("bootstrap")
@click.option(
    "-r",
    "--root",
    "root_path",
    type=click.Path(exists=True),
    default=".",
    help="Project root directory",
)
@click.option(
    "-f",
    "--files",
    multiple=True,
    help="Specific files to seed (default: auto-detect)",
)
@click.option(
    "-t",
    "--type",
    "memory_type",
    default="project",
    type=click.Choice(["project", "pattern", "reference", "conversation"]),
    help="Memory type for all content",
)
@click.option(
    "--promote/--no-promote",
    default=False,
    help="Promote seeded memories to the hot cache (default: no)",
)
@click.option(
    "--tag",
    "tags",
    multiple=True,
    help="Tags to apply to all memories",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress output (for hooks)",
)
@click.pass_context
def bootstrap(
    ctx: click.Context,
    root_path: str,
    files: tuple[str, ...],
    memory_type: str,
    promote: bool,
    tags: tuple[str, ...],
    quiet: bool,
) -> None:
    """Store memories from project documentation files.

    Scans for common documentation files (README.md, CONTRIBUTING.md, etc.)
    and parses them into memories. CLAUDE.md is skipped because Claude Code
    already injects it.

    Examples:

        # Auto-detect and bootstrap from current directory
        memory-mcp-cli bootstrap

        # Bootstrap from specific project root
        memory-mcp-cli bootstrap -r /path/to/project

        # Bootstrap specific files only
        memory-mcp-cli bootstrap -f README.md -f ARCHITECTURE.md

        # Bootstrap and promote everything to the hot cache
        memory-mcp-cli bootstrap --promote

        # JSON output for scripting
        memory-mcp-cli --json bootstrap
    """
    settings = get_settings()
    from rich import get_console

    console = get_console()
    use_json = ctx.obj["json"]

    root = Path(root_path).expanduser().resolve()

    # Determine files to process
    file_paths = [root / f for f in files] if files else find_bootstrap_files(root)

    # Handle empty repo case
    if not file_paths:
        message = "No documentation files found. Create README.md or CONTRIBUTING.md to bootstrap."
        if quiet:
            return
        if use_json:
            click.echo(
                json.dumps(
                    {
                        "success": True,
                        "files_found": 0,
                        "files_processed": 0,
                        "memories_created": 0,
                        "memories_skipped": 0,
                        "hot_cache_promoted": 0,
                        "errors": [],
                        "message": message,
                    }
                )
            )
        else:
            click.echo(message)
        return

    mem_type = MemoryType(memory_type)
    tag_list = list(tags) if tags else None

    storage = Storage(settings)
    try:
        result = storage.bootstrap_from_files(
            file_paths=file_paths,
            root=root,
            memory_type=mem_type,
            promote_to_hot=promote,
            tags=tag_list,
        )
    finally:
        storage.close()

    if quiet:
        return

    if use_json:
        click.echo(json.dumps(result))
    else:
        console.print("[bold]Bootstrap Results[/bold]")
        console.print(f"  Files processed: [cyan]{result.get('files_processed', 0)}[/cyan]")
        console.print(f"  Memories created: [green]{result.get('memories_created', 0)}[/green]")
        console.print(f"  Memories skipped: [yellow]{result.get('memories_skipped', 0)}[/yellow]")
        if promote:
            console.print(
                f"  Hot cache promoted: [magenta]{result.get('hot_cache_promoted', 0)}[/magenta]"
            )
        errors = result.get("errors")
        if isinstance(errors, list) and errors:
            console.print(f"  [red]Warnings: {len(errors)}[/red]")
            for err in errors:
                console.print(f"    [dim]{err}[/dim]")


@click.command("import-beads")
@click.option(
    "-f",
    "--file",
    "filepath",
    type=click.Path(exists=True),
    help="Read from JSONL file (default: pipe from bd export)",
)
@click.option(
    "--include-closed",
    is_flag=True,
    help="Include closed issues (default: open only)",
)
@click.option(
    "--promote",
    is_flag=True,
    help="Promote imported memories to hot cache",
)
@click.option(
    "-p",
    "--project-id",
    help="Project ID override (default: derived from cwd)",
)
@click.pass_context
def import_beads(
    ctx: click.Context,
    filepath: str | None,
    include_closed: bool,
    promote: bool,
    project_id: str | None,
) -> None:
    """Import beads issues as memories.

    Reads JSONL from stdin (pipe from bd export) or a file.

    Examples:

        # Import open issues from current project
        bd export --status open | memory-mcp-cli import-beads

        # Import all issues including closed
        bd export | memory-mcp-cli import-beads --include-closed

        # Import from file and promote to hot cache
        memory-mcp-cli import-beads -f issues.jsonl --promote

        # JSON output for scripting
        bd export | memory-mcp-cli --json import-beads
    """
    import subprocess

    from rich import get_console

    console = get_console()
    use_json = ctx.obj["json"]
    settings = get_settings()

    # Read content from file or stdin
    if filepath:
        content = Path(filepath).read_text(encoding="utf-8")
    else:
        # Try to run bd export if stdin is empty/tty
        if sys.stdin.isatty():
            # No piped input, run bd export directly
            status_filter = [] if include_closed else ["--status", "open"]
            try:
                proc = subprocess.run(
                    ["bd", "export", *status_filter],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                content = proc.stdout
            except FileNotFoundError:
                click.echo(
                    "Error: bd command not found. Install beads or pipe JSONL to stdin.", err=True
                )
                raise SystemExit(1) from None
            except subprocess.TimeoutExpired:
                click.echo("Error: bd export timed out", err=True)
                raise SystemExit(1) from None
        else:
            content = sys.stdin.read()

    if not content.strip():
        click.echo("No issues to import", err=True)
        raise SystemExit(1)

    # Parse JSONL
    issues = []
    for line in content.strip().split("\n"):
        if not line.strip():
            continue
        try:
            issue = json.loads(line)
            # Filter closed if not included
            if not include_closed and issue.get("status") == "closed":
                continue
            issues.append(issue)
        except json.JSONDecodeError:
            continue

    if not issues:
        if use_json:
            click.echo(json.dumps({"success": True, "imported": 0, "skipped": 0}))
        else:
            click.echo("No issues to import")
        return

    # Get project_id if not provided
    if project_id is None and settings.project_awareness_enabled:
        project_id = get_current_project_id(
            str(Path(filepath).resolve().parent) if filepath else None
        )

    storage = Storage(settings)
    # Create session for this import
    session_id = str(uuid.uuid4())
    storage.create_or_get_session(session_id, topic="beads import")

    created, skipped, errors = 0, 0, []

    try:
        for issue in issues:
            # Build memory content from issue
            issue_id = issue.get("id", "")
            title = issue.get("title", "")
            description = issue.get("description", "")
            status = issue.get("status", "open")
            priority = issue.get("priority", 2)
            issue_type = issue.get("issue_type", "task")
            notes = issue.get("notes", "")
            design = issue.get("design", "")

            # Format as structured content
            parts = [f"# {title}", f"**Issue**: {issue_id} ({issue_type}, P{priority}, {status})"]
            if description:
                parts.append(description)
            if notes:
                parts.append(f"**Notes**: {notes}")
            if design:
                parts.append(f"**Design**: {design}")

            content = "\n\n".join(parts)

            if len(content) > settings.max_content_length:
                content = content[: settings.max_content_length]
                errors.append(f"Truncated {issue_id}")

            # Store as project memory with beads tag
            memory_id, is_new = storage.store_memory(
                content=content,
                memory_type=MemoryType.PROJECT,
                source=MemorySource.MANUAL,
                project_id=project_id,
                session_id=session_id,
                tags=["beads", issue_type, f"p{priority}"],
            )

            if is_new:
                created += 1
                if promote:
                    storage.promote_to_hot(memory_id)
            else:
                skipped += 1

    finally:
        storage.close()

    result = {
        "imported": created,
        "skipped": skipped,
        "errors": errors,
        "promoted": created if promote else 0,
    }

    if use_json:
        click.echo(json.dumps({"success": True, **result}))
    else:
        console.print("[bold]Beads Import Results[/bold]")
        console.print(f"  Imported: [green]{created}[/green] memories")
        console.print(f"  Skipped: [yellow]{skipped}[/yellow] duplicates")
        if promote:
            console.print(f"  Promoted: [magenta]{created}[/magenta] to hot cache")
        if errors:
            console.print(f"  [dim]Warnings: {len(errors)}[/dim]")
