"""Read projections used by the local dashboard."""

import json

from memory_mcp.storage import Memory, MemoryType, Storage


def get_projects(s: Storage) -> list[dict]:
    """Get distinct projects from memories and sessions for filtering.

    Returns list of dicts with 'id' (project_id) and 'label' (display name).
    Combines project_id from memories and project_path from sessions.
    """
    with s._connection() as conn:
        # Get distinct project_ids from memories
        memory_projects = conn.execute(
            """
            SELECT DISTINCT project_id
            FROM memories
            WHERE project_id IS NOT NULL AND project_id != ''
            """
        ).fetchall()

        # Get distinct project_paths from sessions
        session_projects = conn.execute(
            """
            SELECT DISTINCT project_path
            FROM sessions
            WHERE project_path IS NOT NULL AND project_path != ''
            """
        ).fetchall()

    # Combine and dedupe
    projects = set()
    for row in memory_projects:
        projects.add(row["project_id"])
    for row in session_projects:
        projects.add(row["project_path"])

    # Convert to list of dicts with id and display label
    result = []
    for project in sorted(projects):
        # Create a short label from the project path/id
        label = project
        if "/" in project:
            parts = project.split("/")
            # For paths like /Users/foo/bar, show just "bar"
            # For github/owner/repo, show "owner/repo"
            if parts[0] == "" and len(parts) > 1:
                # Absolute path - show last component
                label = parts[-1]
            elif parts[0] == "github" and len(parts) >= 3:
                # GitHub format - show owner/repo
                label = "/".join(parts[1:])
            else:
                label = parts[-1]
        result.append({"id": project, "label": label})

    return result


def memory_page(
    s: Storage, query: str, kind: MemoryType | None, owner: str | None, limit: int, offset: int
) -> tuple[list[Memory], int]:
    if query.strip():
        return s.search_page(query, s.list_scope(owner, kind), limit, offset)
    with s._connection() as conn, conn:
        conn.execute("BEGIN")
        return s.list_memories(kind, limit, offset, owner), _count_memories(s, kind, owner)


def _count_memories(
    s: Storage, memory_type: MemoryType | None = None, project_id: str | None = None
) -> int:
    """Count memories with optional type and project filters."""
    with s._connection() as conn:
        predicate, params = s.list_scope(project_id, memory_type).sql()
        query = f"SELECT COUNT(*) FROM memories m WHERE {predicate}"
        return conn.execute(query, params).fetchone()[0]


def _snippet(text: str, length: int = 80) -> str:
    """Truncate text to a short snippet for relationship display."""
    return text[:length] + "..." if len(text) > length else text


def _get_memory_relationships(s: Storage, memory_id: int) -> tuple[list[dict], list[dict]]:
    """Get outgoing and incoming relationships with the other side's snippet.

    Returns:
        (outgoing, incoming) lists of {id, snippet, relation_type}, where id is
        the linked memory's id and snippet is its content truncated to ~80 chars.
    """
    with s._connection() as conn:
        out_rows = conn.execute(
            """
            SELECT m.id AS other_id, m.content AS other_content, r.relation_type
            FROM memory_relationships r
            JOIN memories m ON m.id = r.to_memory_id
            WHERE r.from_memory_id = ?
            ORDER BY r.id
            """,
            (memory_id,),
        ).fetchall()
        in_rows = conn.execute(
            """
            SELECT m.id AS other_id, m.content AS other_content, r.relation_type
            FROM memory_relationships r
            JOIN memories m ON m.id = r.from_memory_id
            WHERE r.to_memory_id = ?
            ORDER BY r.id
            """,
            (memory_id,),
        ).fetchall()

    def shape(rows: list) -> list[dict]:
        return [
            {
                "id": row["other_id"],
                "snippet": _snippet(row["other_content"]),
                "relation_type": row["relation_type"],
            }
            for row in rows
        ]

    return shape(out_rows), shape(in_rows)


def _get_injection_stats(s: Storage) -> dict:
    """Get injection statistics counted from the actual logged resource values.

    ``by_resource`` is an all-time GROUP BY resource, so every resource that has
    logged an injection ('hot-cache', 'recall') is represented.
    """
    with s._connection() as conn:
        today = conn.execute(
            "SELECT COUNT(*) FROM injection_log WHERE injected_at >= date('now')"
        ).fetchone()[0]
        week = conn.execute(
            "SELECT COUNT(*) FROM injection_log WHERE injected_at >= date('now', '-7 days')"
        ).fetchone()[0]
        by_resource = {
            row["resource"]: row["count"]
            for row in conn.execute(
                "SELECT resource, COUNT(*) as count FROM injection_log GROUP BY resource"
            )
        }
    return {"today": today, "week": week, "by_resource": by_resource}


def _count_injections(s: Storage, days: int = 7, resource: str | None = None) -> int:
    """Count injections matching the same day-window and resource filter as the list."""
    params: list = [f"-{days} days"]
    resource_filter = ""
    if resource:
        resource_filter = "AND resource = ?"
        params.append(resource)
    with s._connection() as conn:
        return conn.execute(
            f"SELECT COUNT(*) FROM injection_log "
            f"WHERE injected_at >= datetime('now', ?) {resource_filter}",
            params,
        ).fetchone()[0]


def _get_injections(
    s: Storage,
    days: int = 7,
    resource: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """Get recent injections with memory content."""
    params: list = [f"-{days} days"]
    resource_filter = ""
    if resource:
        resource_filter = "AND il.resource = ?"
        params.append(resource)
    params.extend([limit, offset])

    with s._connection() as conn:
        rows = conn.execute(
            f"""
            SELECT il.id, il.memory_id, il.resource, il.injected_at, il.session_id,
                   m.content
            FROM injection_log il
            LEFT JOIN memories m ON m.id = il.memory_id
            WHERE il.injected_at >= datetime('now', ?)
            {resource_filter}
            ORDER BY il.injected_at DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def _get_sessions(s: Storage, limit: int = 50) -> list[dict]:
    """Get recent sessions with memory counts."""
    with s._connection() as conn:
        rows = conn.execute(
            """
            SELECT
                s.id as session_id,
                s.project_path,
                s.topic,
                s.started_at as created_at,
                s.last_activity_at as ended_at,
                COUNT(m.id) as memory_count,
                SUM(CASE WHEN m.is_hot = 1 THEN 1 ELSE 0 END) as hot_count
            FROM sessions s
            LEFT JOIN memories m ON m.session_id = s.id
            GROUP BY s.id
            ORDER BY s.started_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def _get_session(s: Storage, session_id: str) -> dict | None:
    """Get a single session by ID."""
    with s._connection() as conn:
        row = conn.execute(
            """
            SELECT id as session_id, project_path, topic,
                   started_at as created_at, last_activity_at as ended_at
            FROM sessions
            WHERE id = ?
            """,
            (session_id,),
        ).fetchone()
        return dict(row) if row else None


def _get_session_memories(s: Storage, session_id: str) -> list[dict]:
    """Get all memories for a session."""
    with s._connection() as conn:
        rows = conn.execute(
            """
            SELECT m.*
            FROM memories m
            WHERE m.session_id = ?
            ORDER BY m.created_at DESC
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def stats_history(s: Storage, days: int = 30):
    """Get memory counts by day for time-series charts."""
    with s._connection() as conn:
        rows = conn.execute(
            """
            SELECT
                date(created_at) as day,
                COUNT(*) as count,
                SUM(CASE WHEN is_hot = 1 THEN 1 ELSE 0 END) as hot_count
            FROM memories
            WHERE created_at >= date('now', ?)
            GROUP BY date(created_at)
            ORDER BY day
            """,
            (f"-{days} days",),
        ).fetchall()
        return {"days": [dict(row) for row in rows]}


def graph_data(s: Storage, limit: int = 100):
    """Get knowledge graph data for visualization."""
    with s._connection() as conn:
        nodes_rows = conn.execute(
            """
            SELECT DISTINCT m.id, m.content, m.memory_type
            FROM memories m
            WHERE m.id IN (
                SELECT from_memory_id FROM memory_relationships
                UNION
                SELECT to_memory_id FROM memory_relationships
            )
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        selected = json.dumps([row["id"] for row in nodes_rows])
        edges_rows = conn.execute(
            """
            SELECT from_memory_id, to_memory_id, relation_type
            FROM memory_relationships
            WHERE from_memory_id IN (SELECT value FROM json_each(?))
              AND to_memory_id IN (SELECT value FROM json_each(?))
            LIMIT ?
            """,
            (selected, selected, limit * 2),
        ).fetchall()

    nodes = [
        {
            "id": row["id"],
            "label": row["content"][:40] + "..." if len(row["content"]) > 40 else row["content"],
            "type": row["memory_type"],
        }
        for row in nodes_rows
    ]

    edges = [
        {
            "from": row["from_memory_id"],
            "to": row["to_memory_id"],
            "type": row["relation_type"],
        }
        for row in edges_rows
    ]

    return {"nodes": nodes, "edges": edges}
