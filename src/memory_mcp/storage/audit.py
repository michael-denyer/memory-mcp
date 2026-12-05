"""Audit logging."""

from __future__ import annotations

import sqlite3

from memory_mcp.logging import get_logger
from memory_mcp.models import AuditOperation
from memory_mcp.storage.core import Database

log = get_logger("storage.audit")


def _record_audit(
    db: Database,
    conn: sqlite3.Connection,
    operation: AuditOperation,
    target_type: str | None = None,
    target_id: int | None = None,
    details: str | None = None,
) -> None:
    """Record a destructive operation in the audit log.

    Args:
        conn: Active database connection (should be in transaction).
        operation: The type of destructive operation.
        target_type: Type of target (memory, pattern, etc).
        target_id: ID of the affected target.
        details: JSON string with additional details (before/after state).
    """
    conn.execute(
        """
        INSERT INTO audit_log (operation, target_type, target_id, details)
        VALUES (?, ?, ?, ?)
        """,
        (operation.value, target_type, target_id, details),
    )


def cleanup_old_audit_logs(db: Database, retention_days: int = 30) -> int:
    """Delete audit log entries older than retention period.

    Args:
        retention_days: Days to keep audit logs (default 30).

    Returns:
        Number of entries deleted.
    """
    with db.transaction() as conn:
        cursor = conn.execute(
            "DELETE FROM audit_log WHERE timestamp < datetime('now', ?)",
            (f"-{retention_days} days",),
        )
        deleted = cursor.rowcount
        if deleted > 0:
            log.info(
                "Deleted {} old audit log entries (older than {} days)", deleted, retention_days
            )
        return deleted
