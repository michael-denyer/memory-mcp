"""Retrieval quality tracking tools: mark_memory_used."""

from memory_mcp.responses import success_response
from memory_mcp.server.app import get_current_session_id, get_storage


def mark_memory_used(
    memory_id: int,
    feedback: str | None = None,
    session_id: str | None = None,
) -> dict:
    """Mark a memory as actually used/helpful after recall.

    Call this when a recalled memory was useful in your response.
    Helps improve ranking by tracking which memories are valuable.

    Args:
        memory_id: ID of the memory that was useful
        feedback: Optional feedback (e.g., "helpful", "partially_helpful")

    Returns:
        Success response with update count
    """
    storage = get_storage()
    updated = storage.mark_retrieval_used(
        memory_id, feedback=feedback, session_id=get_current_session_id(session_id)
    )
    if updated > 0:
        return success_response(
            f"Marked memory {memory_id} as used",
            updated_count=updated,
        )
    return success_response(
        "No uncredited delivery for this session. Pass the session_id used for recall.",
        updated_count=0,
    )
