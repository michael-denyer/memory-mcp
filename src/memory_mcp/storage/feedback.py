"""Persist a delivery and credit it once within the caller's transaction."""

import sqlite3

from memory_mcp.scoring import get_bayesian_helpfulness


def _refresh(conn: sqlite3.Connection, mid: int) -> None:
    row = conn.execute(
        "SELECT used_count, exposure_count FROM memories WHERE id=?", (mid,)
    ).fetchone()
    conn.execute(
        "UPDATE memories SET utility_score=? WHERE id=?", (get_bayesian_helpfulness(*row), mid)
    )


def expose(
    conn: sqlite3.Connection,
    mid: int,
    batch: str,
    resource: str,
    session: str | None,
    project: str | None,
    event: int | None = None,
) -> int:
    row = conn.execute(
        """INSERT INTO injection_log (memory_id,batch_id,resource,session_id,project_id,event_id)
           VALUES (?,?,?,?,?,?) RETURNING id""",
        (mid, batch, resource, session, project, event),
    ).fetchone()
    conn.execute("UPDATE memories SET exposure_count=exposure_count+1 WHERE id=?", (mid,))
    _refresh(conn, mid)
    return row[0]


def credit(conn: sqlite3.Connection, exposure: int, kind: str, feedback: str | None = None) -> int:
    row = conn.execute(
        """UPDATE injection_log SET credit=? WHERE id=? AND credit IS NULL
           RETURNING memory_id, event_id""",
        (kind, exposure),
    ).fetchone()
    if row is None:
        return 0
    mid, event = row
    conn.execute(
        """UPDATE memories SET used_count=used_count+1,
                    last_used_at=CURRENT_TIMESTAMP WHERE id=?""",
        (mid,),
    )
    if event is not None:
        conn.execute(
            "UPDATE retrieval_events SET was_used=1,feedback=? WHERE id=?",
            (feedback or kind, event),
        )
    _refresh(conn, mid)
    return 1
