"""Relationship tools: link_memories, get_related_memories."""

from typing import Annotated, Literal

from pydantic import Field

from memory_mcp.responses import (
    RelatedMemoryResponse,
    RelationshipResponse,
    error_response,
    memory_to_response,
    relation_to_response,
)
from memory_mcp.server.app import get_storage
from memory_mcp.storage import RelationType

RelationTypeLiteral = Literal[
    "relates_to", "depends_on", "supersedes", "refines", "contradicts", "elaborates", "mentions"
]
DirectionLiteral = Literal["outgoing", "incoming", "both"]


def parse_relation_type(relation_type: str) -> RelationType | None:
    """Parse relation type string, returning None if invalid."""
    try:
        return RelationType(relation_type)
    except ValueError:
        return None


def invalid_relation_type_error() -> dict:
    """Return error for invalid relation type."""
    return error_response(f"Invalid relation_type. Use: {[t.value for t in RelationType]}")


def link_memories(
    from_memory_id: Annotated[int, Field(description="Source memory ID")],
    to_memory_id: Annotated[int, Field(description="Target memory ID")],
    relation_type: Annotated[
        RelationTypeLiteral,
        Field(
            description=(
                "Relationship type: 'relates_to' (general), 'depends_on' (prerequisite), "
                "'supersedes' (replaces), 'refines' (more specific), 'contradicts' (conflict), "
                "'elaborates' (more detail), 'mentions' (references entity)"
            )
        ),
    ],
) -> RelationshipResponse | dict:
    """Create a typed relationship between two memories.

    Use this to build a knowledge graph connecting related concepts.
    Relationships are directional: from_memory -[relation_type]-> to_memory.

    Examples:
    - "Python 3.12 features" -[supersedes]-> "Python 3.11 features"
    - "Auth implementation" -[depends_on]-> "Database schema"
    - "API endpoint details" -[elaborates]-> "API overview"
    - "Project notes" -[mentions]-> "PostgreSQL" (entity extraction)
    """
    storage = get_storage()
    rel_type = parse_relation_type(relation_type)
    if rel_type is None:
        return invalid_relation_type_error()

    relation = storage.link_memories(from_memory_id, to_memory_id, rel_type)
    if relation is None:
        return error_response(
            f"Failed to link memories #{from_memory_id} -> #{to_memory_id}. "
            "Check that both memories exist and aren't already linked with this type."
        )

    return relation_to_response(relation)


def get_related_memories(
    memory_id: Annotated[int, Field(description="Memory ID to find relationships for")],
    relation_type: Annotated[
        RelationTypeLiteral | None,
        Field(description="Filter by relation type"),
    ] = None,
    direction: Annotated[
        DirectionLiteral,
        Field(
            description=(
                "Direction: 'outgoing' (from this memory), "
                "'incoming' (to this memory), or 'both' (default)"
            )
        ),
    ] = "both",
) -> list[RelatedMemoryResponse] | dict:
    """Get memories related to a given memory.

    Returns related memories along with their relationship information.
    Use this to explore the knowledge graph around a specific concept.
    """
    storage = get_storage()
    if direction not in ("outgoing", "incoming", "both"):
        return error_response("Invalid direction. Use: 'outgoing', 'incoming', or 'both'")

    rel_type = None
    if relation_type:
        rel_type = parse_relation_type(relation_type)
        if rel_type is None:
            return invalid_relation_type_error()

    related = storage.get_related(memory_id, rel_type, direction)

    return [
        RelatedMemoryResponse(
            memory=memory_to_response(memory),
            relationship=relation_to_response(relation),
        )
        for memory, relation in related
    ]
