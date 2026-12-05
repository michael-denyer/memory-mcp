---
name: test-memory
description: Exercise the registered Memory MCP tools and resources against a disposable database
allowed-tools: "mcp__memory__*"
---

# Memory MCP live checks

Use a disposable database selected with `MEMORY_MCP_DB_PATH`. Confirm the
server is using that database before changing records or running maintenance.
Use one unique session ID on every call that accepts it. Track the IDs returned
by the server. Consult [the reference](../../../docs/REFERENCE.md#tools) for parameters.

1. Use `memory_stats` to establish the initial count. Use `remember` to save two
   similar rules with different numbers. Repeat the first rule. Check with
   `list_memories` that both distinct records survive and the repeat reuses its ID.
   Use `update_memory` to change the tags and verify both IDs are unchanged.
2. Use `recall` to find a rule, then call `mark_memory_used` twice on the same
   delivery. Verify only one use was credited.
3. Use `promote`, `pin` and `hot_cache_status` to check promotion and pin state.
   Read `memory://hot-cache`, `memory://project-context` and, when enabled,
   `memory://promoted-memories`. Use `unpin` and `demote` and verify the cold record survives.
4. Use `link_memories` and `get_related_memories` to check a directed relationship.
   Check that recall with expansion still respects project and type filters.
5. Use `bootstrap_project` on a temporary Git project with a README. Check its
   project ID and verify that a path outside the selected root is rejected.
6. Store an episodic record, call `end_session` and inspect the conversion and
   promotion counts separately. Run `db_maintenance` only in the disposable database.
7. Use `forget` only for IDs created in this run. Check the final count.
   Report individual failures and checks that could not be exercised.
