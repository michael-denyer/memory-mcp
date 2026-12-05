"""CLI commands for memory-mcp.

These commands can be called from shell scripts and Claude Code hooks.
"""

import json
import sys

import click

from memory_mcp.cli_hooks import hot_cache, log_response, pre_compact
from memory_mcp.cli_imports import bootstrap, import_beads, seed
from memory_mcp.config import get_settings
from memory_mcp.logging import get_logger
from memory_mcp.storage import MemoryType, Storage


class _LazyConsole:
    """Defer importing rich until a command prints formatted output."""

    def __init__(self) -> None:
        self._console = None

    def __getattr__(self, name: str):
        if self._console is None:
            from rich.console import Console

            self._console = Console()
        return getattr(self._console, name)


def Table(*args, **kwargs):  # noqa: N802
    """Lazy factory for rich.table.Table."""
    from rich.table import Table as RichTable

    return RichTable(*args, **kwargs)


console = _LazyConsole()
log = get_logger("cli")


@click.group()
@click.option("--json", "use_json", is_flag=True, help="Output in JSON format")
@click.pass_context
def cli(ctx: click.Context, use_json: bool) -> None:
    """CLI commands for memory-mcp."""
    ctx.ensure_object(dict)
    ctx.obj["json"] = use_json


for command in (hot_cache, log_response, pre_compact, bootstrap, seed, import_beads):
    cli.add_command(command)


@cli.command("db-rebuild-vectors")
@click.option(
    "--batch-size",
    default=100,
    type=int,
    help="Memories to embed per batch (default 100)",
)
@click.option(
    "--clear-only",
    is_flag=True,
    help="Only clear vectors, don't re-embed",
)
@click.pass_context
def db_rebuild_vectors(ctx: click.Context, batch_size: int, clear_only: bool) -> None:
    """Rebuild all memory vectors with the current embedding model.

    Use this to fix dimension mismatch errors or when switching models.
    Memories are preserved - only the vector embeddings are rebuilt.

    Examples:

        # Rebuild all vectors
        memory-mcp-cli db-rebuild-vectors

        # Just clear vectors (faster, but recall won't work)
        memory-mcp-cli db-rebuild-vectors --clear-only

        # JSON output for scripting
        memory-mcp-cli --json db-rebuild-vectors
    """
    use_json = ctx.obj["json"]
    settings = get_settings()

    storage = Storage(settings)
    try:
        if clear_only:
            clear_result = storage.clear_vectors()
            result = {
                **clear_result,
                "memories_total": 0,
                "memories_embedded": 0,
                "memories_failed": 0,
            }
        else:
            result = storage.rebuild_vectors(batch_size=batch_size)

        if use_json:
            click.echo(json.dumps({"success": True, **result}))
        else:
            console.print("[bold]Vector Rebuild Results[/bold]")
            console.print(f"  Vectors cleared: [yellow]{result['vectors_cleared']}[/yellow]")
            if not clear_only:
                embedded = result["memories_embedded"]
                total = result["memories_total"]
                console.print(f"  Memories embedded: [green]{embedded}[/green]/{total}")
                failed = result.get("memories_failed", 0)
                if failed > 0:
                    console.print(f"  [red]Failed: {failed}[/red]")
            console.print(f"  New model: [cyan]{result['new_model']}[/cyan]")
            console.print(f"  New dimension: [cyan]{result['new_dimension']}[/cyan]")
    except Exception as e:
        if use_json:
            click.echo(json.dumps({"success": False, "error": str(e)}))
        else:
            console.print(f"[red]Error: {e}[/red]")
        raise SystemExit(1) from e
    finally:
        storage.close()


def _display_consolidation_preview(result: dict) -> None:
    """Display dry-run consolidation preview."""
    console.print("[bold]Consolidation Preview (dry run)[/bold]")
    clusters = result.get("clusters", [])

    if not clusters:
        console.print("[dim]No clusters found - nothing to consolidate[/dim]")
        return

    console.print(f"  Clusters found: [cyan]{result.get('cluster_count', 0)}[/cyan]")
    console.print(
        f"  Memories in clusters: [cyan]{result.get('total_memories_in_clusters', 0)}[/cyan]"
    )
    console.print(f"  Would delete: [yellow]{result.get('memories_to_delete', 0)}[/yellow]")
    console.print(f"  Space savings: [green]{result.get('space_savings_pct', 0)}%[/green]")

    console.print("\n[bold]Clusters:[/bold]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Rep. ID", width=8)
    table.add_column("Members", width=8)
    table.add_column("Similarity", width=10)
    table.add_column("Access Count", width=12)

    max_display = 10
    for cluster in clusters[:max_display]:
        table.add_row(
            str(cluster.get("representative_id", "")),
            str(cluster.get("member_count", "")),
            f"{cluster.get('avg_similarity', 0):.3f}",
            str(cluster.get("total_access_count", "")),
        )
    console.print(table)

    remaining = len(clusters) - max_display
    if remaining > 0:
        console.print(f"  [dim]... and {remaining} more clusters[/dim]")

    console.print("\n[dim]Run without --dry-run to apply changes[/dim]")


def _display_consolidation_results(result: dict) -> None:
    """Display actual consolidation results."""
    console.print("[bold]Consolidation Results[/bold]")
    console.print(f"  Clusters processed: [cyan]{result.get('clusters_processed', 0)}[/cyan]")
    console.print(f"  Memories deleted: [yellow]{result.get('memories_deleted', 0)}[/yellow]")

    errors = result.get("errors", [])
    if errors:
        console.print(f"  [red]Errors: {len(errors)}[/red]")
        for err in errors:
            console.print(f"    [dim]{err}[/dim]")


@cli.command("consolidate")
@click.option(
    "-t",
    "--type",
    "memory_type",
    default=None,
    type=click.Choice(["project", "pattern", "reference", "conversation"]),
    help="Only consolidate memories of this type",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview consolidation without making changes",
)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="Legacy option. Only exact duplicates are eligible.",
)
@click.pass_context
def consolidate(
    ctx: click.Context,
    memory_type: str | None,
    dry_run: bool,
    threshold: float | None,
) -> None:
    """Consolidate exact duplicates with matching provenance.

    Finds matching records within one project and memory type,
    keeping the best representative from each cluster.

    Examples:

        # Preview what would be consolidated (dry run)
        memory-mcp-cli consolidate --dry-run

        # Run consolidation
        memory-mcp-cli consolidate

        # Only consolidate pattern memories
        memory-mcp-cli consolidate -t pattern

        # Use stricter similarity threshold
        memory-mcp-cli consolidate --threshold 0.9

        # JSON output for scripting
        memory-mcp-cli --json consolidate --dry-run
    """
    use_json = ctx.obj["json"]
    mem_type = MemoryType(memory_type) if memory_type else None
    settings = get_settings()

    if threshold is not None and not 0 <= threshold <= 1:
        raise click.BadParameter("threshold must be between 0 and 1")

    storage = Storage(settings)
    try:
        result = storage.run_consolidation(memory_type=mem_type, dry_run=dry_run)

        if use_json:
            click.echo(json.dumps({"success": True, "dry_run": dry_run, **result}))
        elif dry_run:
            _display_consolidation_preview(result)
        else:
            _display_consolidation_results(result)
    finally:
        storage.close()


@cli.command("dashboard")
@click.option("--host", default="127.0.0.1", help="Loopback IP address or localhost")
@click.option("--port", default=8765, type=int, help="Port to bind to")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development")
def dashboard(host: str, port: int, reload: bool) -> None:
    """Launch the web dashboard for Memory MCP.

    Opens a browser-based interface for viewing and managing memories.

    Examples:

        # Start dashboard on default port
        memory-mcp-cli dashboard

        # Use a different port
        memory-mcp-cli dashboard --port 9000

        # Enable auto-reload for development
        memory-mcp-cli dashboard --reload
    """
    from memory_mcp.dashboard import run_dashboard

    console.print("[bold]Starting Memory MCP Dashboard[/bold]")
    console.print(f"  URL: [cyan]http://{host}:{port}[/cyan]")
    console.print("  Press Ctrl+C to stop\n")

    try:
        run_dashboard(host=host, port=port, reload=reload)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("status")
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show memory system status with hot cache contents."""
    use_json = ctx.obj["json"]
    settings = get_settings()

    storage = Storage(settings)
    try:
        stats = storage.get_hot_cache_stats()
        hot_memories = storage.get_hot_memories()
        metrics = storage.get_hot_cache_metrics()
        memory_stats = storage.get_stats()

        if use_json:
            click.echo(
                json.dumps(
                    {
                        "memory_stats": memory_stats,
                        "hot_cache": stats,
                        "metrics": metrics.to_dict(),
                        "hot_memories": [
                            {"id": m.id, "content": m.content[:100], "type": m.memory_type.value}
                            for m in hot_memories
                        ],
                    }
                )
            )
            return

        # Header
        console.print("\n[bold cyan]Memory MCP Status[/bold cyan]")
        console.print(f"Database: {settings.db_path}")

        # Memory overview
        console.print("\n[bold]Memory Overview:[/bold]")
        overview_table = Table(show_header=False, box=None)
        overview_table.add_column("Metric", style="dim")
        overview_table.add_column("Value", style="bold")
        overview_table.add_row("Total memories", str(memory_stats["total_memories"]))
        overview_table.add_row(
            "Hot cache", f"{memory_stats['hot_cache_count']}/{stats['max_items']}"
        )

        # Type breakdown
        by_type = memory_stats.get("by_type", {})
        if by_type:
            type_str = ", ".join(f"{t}: {c}" for t, c in sorted(by_type.items()))
            overview_table.add_row("By type", type_str)

        # Source breakdown
        by_source = memory_stats.get("by_source", {})
        if by_source:
            source_str = ", ".join(f"{s}: {c}" for s, c in sorted(by_source.items()))
            overview_table.add_row("By source", source_str)

        console.print(overview_table)

        # Hot cache stats
        console.print("\n[bold]Hot Cache Metrics:[/bold]")
        stats_table = Table(show_header=False, box=None)
        stats_table.add_column("Metric", style="dim")
        stats_table.add_column("Value", style="bold")

        stats_table.add_row("Cache hits", str(metrics.hits))
        stats_table.add_row("Cache misses", str(metrics.misses))
        stats_table.add_row("Promotions", str(metrics.promotions))
        stats_table.add_row("Evictions", str(metrics.evictions))

        total = metrics.hits + metrics.misses
        if total > 0:
            hit_rate = metrics.hits / total * 100
            stats_table.add_row("Hit rate", f"{hit_rate:.1f}%")

        console.print(stats_table)

        # Hot memories table
        if not hot_memories:
            console.print("\n[dim]Hot cache is empty[/dim]")
        else:
            console.print("\n[bold]Hot Cache Contents:[/bold]")
            mem_table = Table(show_header=True, header_style="bold magenta")
            mem_table.add_column("ID", style="dim", width=6)
            mem_table.add_column("Type", width=12)
            mem_table.add_column("Content", width=60)
            mem_table.add_column("Pinned", width=6)

            max_display = 10
            for mem in hot_memories[:max_display]:
                content = mem.content.replace("\n", " ")
                preview = content[:57] + "..." if len(content) > 60 else content
                pinned = "[pin]" if mem.is_pinned else ""
                mem_table.add_row(str(mem.id), mem.memory_type.value, preview, pinned)

            console.print(mem_table)

            remaining = len(hot_memories) - max_display
            if remaining > 0:
                console.print(f"  ... and {remaining} more")

    finally:
        storage.close()


@cli.command("recategorize")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview changes without updating database",
)
@click.option(
    "--uncategorized-only",
    is_flag=True,
    default=True,
    help="Only recategorize memories without a category (default: True)",
)
@click.option(
    "--all",
    "recategorize_all",
    is_flag=True,
    help="Recategorize all memories, including those with existing categories",
)
@click.pass_context
def recategorize(
    ctx: click.Context,
    dry_run: bool,
    uncategorized_only: bool,
    recategorize_all: bool,
) -> None:
    """Re-run category inference on existing memories.

    Useful after adding new category patterns to update old memories.

    Examples:

        # Preview what would change (dry-run)
        memory-mcp-cli recategorize --dry-run

        # Recategorize all uncategorized memories
        memory-mcp-cli recategorize

        # Recategorize ALL memories (overwrite existing categories)
        memory-mcp-cli recategorize --all

        # JSON output for scripting
        memory-mcp-cli --json recategorize
    """
    use_json = ctx.obj["json"]
    settings = get_settings()

    storage = Storage(settings)
    try:
        result = storage.recategorize(recategorize_all, dry_run)
        if use_json:
            click.echo(json.dumps({"success": True, **result}))
        else:
            action = "Would update" if dry_run else "Updated"
            count = result["would_update"] if dry_run else result["updated"]

            console.print(f"[bold]Recategorize Results ({result['filter']} memories)[/bold]")
            console.print(f"  Total checked: [cyan]{result['total_checked']}[/cyan]")
            console.print(f"  {action}: [green]{count}[/green]")
            console.print(f"  Unchanged: [dim]{result['unchanged']}[/dim]")

            if result["changes"]:
                console.print("\n[bold]Changes:[/bold]")
                table = Table(show_header=True)
                table.add_column("ID", style="cyan", width=6)
                table.add_column("Old", style="dim", width=12)
                table.add_column("New", style="green", width=12)
                table.add_column("Preview", width=50)
                for u in result["changes"]:
                    table.add_row(
                        str(u["id"]),
                        u["old"] or "(none)",
                        u["new"] or "(none)",
                        u["preview"],
                    )
                console.print(table)
                if count > 20:
                    console.print(f"  [dim]...and {count - 20} more[/dim]")

            if dry_run:
                console.print(
                    "\n[yellow]Dry run - no changes made. Run without --dry-run to apply.[/yellow]"
                )

    except Exception as e:
        if use_json:
            click.echo(json.dumps({"success": False, "error": str(e)}))
        else:
            console.print(f"[red]Error: {e}[/red]")
        raise SystemExit(1) from e
    finally:
        storage.close()


def main() -> int:
    """Main CLI entry point."""
    try:
        cli(standalone_mode=False)
        return 0
    except click.ClickException as e:
        e.show()
        return 1
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1


if __name__ == "__main__":
    sys.exit(main())
