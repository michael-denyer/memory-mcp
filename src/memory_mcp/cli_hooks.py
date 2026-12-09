"""Claude Code session hooks."""

import hashlib
import json
import re
import sys
from pathlib import Path

import click

from memory_mcp.config import Settings, get_settings
from memory_mcp.formatting import format_hot_cache_for_injection
from memory_mcp.logging import get_logger
from memory_mcp.project import get_current_project_id
from memory_mcp.storage import MemoryType, Storage

log = get_logger("cli")

_SESSION_ID_RE = re.compile(r"[a-zA-Z0-9_-]{1,128}")


def _is_valid_session_id(session_id: object) -> bool:
    """Return True when session_id is a safe identifier without path separators."""
    return isinstance(session_id, str) and bool(_SESSION_ID_RE.fullmatch(session_id))


def _session_id_from_stdin() -> str | None:
    """Read the session id from Claude Code's hook payload on stdin."""
    if sys.stdin.isatty():
        return None

    raw = sys.stdin.read().strip()
    if not raw:
        return None

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None

    session_id = payload.get("session_id")
    return session_id if isinstance(session_id, str) else None


def _injection_stamp_path(settings: Settings, session_id: str | None) -> Path | None:
    """Locate the file holding the hash of what this session was already shown.

    The filename is a digest of the session id, not the id itself: the id
    arrives from hook stdin, where a value like `../../x` would otherwise
    write outside the injection directory.
    """
    if not session_id:
        return None

    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return settings.db_path.parent / "injected" / digest


def _print_hot_cache(force: bool, bind_session: bool) -> None:
    """Print the hot cache once per session unless forced, and log the injection."""
    session_id = _session_id_from_stdin()
    settings = get_settings()

    stamp_path = _injection_stamp_path(settings, session_id)
    if force and stamp_path is not None:
        # Forcing means Claude's context was reset, so whatever this session
        # was shown is gone even if this run then prints nothing.
        stamp_path.unlink(missing_ok=True)

    storage = Storage(settings)
    try:
        if bind_session and session_id and _is_valid_session_id(session_id):
            storage.create_or_get_session(session_id, project_path=str(Path.cwd()))
            click.echo(
                f"Pass session_id='{session_id}' to every memory MCP remember, "
                "recall or mark_memory_used call in this session."
            )
        project_id = get_current_project_id() if settings.project_awareness_enabled else None
        memories = storage.get_hot_cache(scope=storage.cache_scope(project_id, automatic=True))
        if not memories:
            return

        text = format_hot_cache_for_injection(memories, settings.hot_cache_display_max_chars)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

        if (
            stamp_path is not None
            and stamp_path.exists()
            and stamp_path.read_text(encoding="utf-8").strip() == digest
        ):
            return

        click.echo(text)

        if stamp_path is not None:
            stamp_path.parent.mkdir(parents=True, exist_ok=True)
            stamp_path.write_text(digest, encoding="utf-8")

        storage.log_injections_batch(
            memory_ids=[m.id for m in memories],
            resource="hook",
            session_id=session_id,
            project_id=project_id,
        )
    finally:
        storage.close()


@click.command("hot-cache")
@click.option("--force", is_flag=True, help="Print even if this session already saw this text")
@click.option("--bind-session", is_flag=True, help="Share the client session for MCP calls")
def hot_cache(force: bool, bind_session: bool) -> None:
    """Print the hot cache for Claude Code to inject as context.

    Claude Code adds a hook's plain stdout to the conversation, so this is the
    only path that puts memories in front of Claude with no tool call. The
    SessionStart hook runs it with --force; UserPromptSubmit runs it without,
    so unchanged text is printed once per session instead of every turn.
    """
    try:
        _print_hot_cache(force, bind_session)
    except Exception as e:  # a failing hook must never block Claude's turn
        click.echo(f"hot-cache failed: {e}", err=True)


def _text_of_content(content: object) -> str:
    """Extract the text of one transcript turn.

    Claude Code writes a turn's `content` as a bare string on many real
    transcripts and as a list of typed blocks on the rest.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _last_reply(path: Path) -> str | None:
    """Read at most the final MiB and 200 records of an append-only transcript."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 1024 * 1024))
            records = stream.read(1024 * 1024).splitlines()[-200:]
    except OSError:
        return None
    for line in reversed(records):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        msg = entry.get("message") if isinstance(entry, dict) else None
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            reply = _text_of_content(msg.get("content"))
            if reply:
                return reply
    return None


def _resolve_transcript_path(
    raw_transcript_path: object,
    session_id: str | None,
    raw_project_path: object,
) -> Path | None:
    """Resolve a transcript file from hook input, returning None on invalid or missing paths."""
    if (
        isinstance(raw_transcript_path, str)
        and raw_transcript_path
        and "\x00" not in raw_transcript_path
    ):
        try:
            direct = Path(raw_transcript_path)
            if direct.exists():
                return direct
        except (ValueError, OSError):
            pass

    if (
        session_id
        and isinstance(raw_project_path, str)
        and raw_project_path
        and "\x00" not in raw_project_path
    ):
        project_slug = raw_project_path.replace("/", "-")
        try:
            projects_root = (Path.home() / ".claude" / "projects").resolve()
            candidate = (projects_root / project_slug / f"{session_id}.jsonl").resolve()
            if candidate.is_relative_to(projects_root) and candidate.exists():
                return candidate
        except (ValueError, OSError):
            return None

    return None


@click.command("log-response")
@click.pass_context
def log_response(ctx: click.Context) -> None:
    """Mark injected memories that Claude's reply used, then run maintenance.

    This is called by Claude Code's Stop hook. It reads the hook input from
    stdin, finds the transcript, and matches the last assistant response
    against memories injected earlier in the session.

    The hook input JSON should contain either:
    - transcript_path: Direct path to the transcript file
    - session_id + project_path: To derive the transcript location
    """

    settings = get_settings()

    # Read hook input from stdin
    hook_input = sys.stdin.read().strip()
    if not hook_input:
        return

    try:
        data = json.loads(hook_input)
    except json.JSONDecodeError:
        return

    if not isinstance(data, dict):
        return
    raw_session_id = data.get("session_id") or data.get("sessionId")
    session_id = raw_session_id if _is_valid_session_id(raw_session_id) else None

    # Find transcript path (multiple formats supported)
    transcript_obj = data.get("transcript")
    nested_transcript_path = (
        transcript_obj.get("path") if isinstance(transcript_obj, dict) else None
    )
    raw_transcript_path = (
        data.get("transcript_path") or data.get("transcriptPath") or nested_transcript_path
    )
    raw_project_path = (
        data.get("project_path")
        or data.get("projectPath")
        or data.get("cwd")
        or data.get("workspace_path")
    )
    transcript = _resolve_transcript_path(raw_transcript_path, session_id, raw_project_path)
    if transcript is None:
        return

    last_response = _last_reply(transcript)
    if not last_response:
        return

    storage = Storage(settings)
    try:
        try:
            project_id = (
                get_current_project_id(data.get("cwd"))
                if settings.project_awareness_enabled
                else None
            )
            marked = storage.mark_used_memories(
                last_response, session_id=session_id, project_id=project_id
            )
            if marked:
                log.info(f"auto-marked {marked} injected memories as used")
        except Exception as e:
            log.warning(f"auto-mark failed (non-fatal): {e}")

        try:
            # The Stop hook is the only unattended caller of maintenance;
            # otherwise demotion waits for someone to invoke an MCP tool.
            storage.run_periodic_hook_maintenance()
        except Exception as e:  # maintenance must never fail the Stop hook
            click.echo(f"hot cache maintenance failed: {e}", err=True)
    finally:
        storage.close()


@click.command("pre-compact")
@click.pass_context
def pre_compact(ctx: click.Context) -> None:
    """Consolidate session memories before conversation compaction.

    Called by Claude Code's PreCompact hook. Reads hook input from stdin,
    extracts session info, and runs end_session() to promote top episodic
    memories to long-term storage.

    Exits 0 even on errors so a failure never blocks compaction.
    """
    settings = get_settings()
    use_json = ctx.obj["json"]

    # Read hook input from stdin
    hook_input = sys.stdin.read().strip()
    if not hook_input:
        if use_json:
            click.echo(json.dumps({"success": True, "action": "skipped", "reason": "no_input"}))
        return

    try:
        data = json.loads(hook_input)
    except json.JSONDecodeError:
        if use_json:
            click.echo(json.dumps({"success": True, "action": "skipped", "reason": "invalid_json"}))
        return

    if not isinstance(data, dict):
        if use_json:
            click.echo(json.dumps({"success": True, "action": "skipped", "reason": "invalid_json"}))
        return

    # Extract session_id from various possible field names
    session_obj = data.get("session")
    session_id = (
        data.get("session_id")
        or data.get("sessionId")
        or (session_obj.get("id") if isinstance(session_obj, dict) else None)
    )

    if not session_id:
        if use_json:
            click.echo(
                json.dumps({"success": True, "action": "skipped", "reason": "no_session_id"})
            )
        return

    storage = Storage(settings)
    try:
        # Run end_session to promote episodic memories to long-term storage
        result = storage.end_session(
            session_id=session_id,
            promote_top=True,
            promote_type=MemoryType.PROJECT,
        )

        if not result["success"]:
            if use_json:
                click.echo(json.dumps(result))
            else:
                click.echo(result["error"], err=True)
            return
        if use_json:
            click.echo(
                json.dumps(
                    {
                        "success": True,
                        "action": "consolidated",
                        "hot_promoted_count": result["hot_promoted_count"],
                        "session_id": session_id,
                        "promoted_count": result.get("promoted_count", 0),
                        "top_memories": result.get("top_memories", []),
                    }
                )
            )
        else:
            promoted = result.get("promoted_count", 0)
            if promoted > 0:
                click.echo(f"Pre-compact: promoted {promoted} memories from session")
    except Exception as e:
        # Silent failure for hooks - don't block compaction
        if use_json:
            click.echo(json.dumps({"success": False, "error": str(e)}))
        # Always exit 0 to not block compaction
    finally:
        storage.close()
