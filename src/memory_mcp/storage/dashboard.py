"""Read a page and its matching count from the same snapshot."""

from memory_mcp.storage import Memory, MemoryType, Storage


def memory_page(
    s: Storage, query: str, kind: MemoryType | None, owner: str | None, limit: int, offset: int
) -> tuple[list[Memory], int]:
    if query.strip():
        return s.search_page(query, s.list_scope(owner, kind), limit, offset)
    with s._connection() as conn, conn:
        conn.execute("BEGIN")
        return s.list_memories(kind, limit, offset, owner), s.count_memories(kind, owner)
