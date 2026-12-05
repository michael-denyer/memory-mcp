"""Visibility rules shared by vector, keyword, cache and graph reads."""

import hashlib
from dataclasses import dataclass

from memory_mcp.models import Memory, MemoryType


@dataclass(frozen=True)
class Scope:
    # An empty tuple allows all projects. (None,) selects global records alone.
    owners: tuple[str | None, ...] = ()
    types: tuple[MemoryType, ...] = ()

    @classmethod
    def project(cls, project_id: str | None, include_global: bool) -> "Scope":
        if project_id and include_global:
            return cls((project_id, None))
        return cls((project_id,))

    def contains(self, memory: Memory) -> bool:
        return (not self.owners or memory.project_id in self.owners) and (
            not self.types or memory.memory_type in self.types
        )

    def sql(self, tag: str | None = None, category: str | None = None) -> tuple[str, tuple]:
        """Return a parameterized predicate for the memories alias m."""
        predicates = []
        if self.owners:
            predicates.append("(" + " OR ".join("m.project_id IS ?" for _ in self.owners) + ")")
        if self.types:
            predicates.append("m.memory_type IN (" + ",".join("?" for _ in self.types) + ")")
        params: tuple = self.owners + self.types
        if tag:
            predicates.append(
                "EXISTS (SELECT 1 FROM memory_tags t WHERE t.memory_id=m.id AND t.tag=?)"
            )
            params += (tag,)
        if category:
            predicates.append("m.category = ?")
            params += (category,)
        return " AND ".join(predicates) or "1", params


ALL_PROJECTS = Scope()


def memory_key(owner: str | None, content: str) -> str:
    """Preserve global hashes and give scoped hashes a disjoint namespace."""
    if owner is None:
        return hashlib.sha256(content.encode()).hexdigest()
    payload = f"{len(owner)}:{owner}{content}"
    return "p:" + hashlib.sha256(payload.encode()).hexdigest()
