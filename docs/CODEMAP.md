# Memory MCP code map

## Entry points

| Surface | Start here | Ownership |
| --- | --- | --- |
| MCP | [Server factory](../src/memory_mcp/server/__init__.py) | Registers the [tools and resources](REFERENCE.md#tools). Each server lifespan owns its runtime. |
| Claude Code | [Session hooks](../src/memory_mcp/cli_hooks.py) | Injects visible memories, attributes replies and ends sessions. |
| CLI | [Commands](../src/memory_mcp/cli.py) and [imports](../src/memory_mcp/cli_imports.py) | Parses options, renders results and closes storage. |
| Dashboard | [App factory](../src/memory_mcp/dashboard/app.py) | Checks request origin and authentication, uses read-only search and exposes explicit mutations. |

## Storage

[Storage](../src/memory_mcp/storage/facade.py) binds the public methods. The
[database](../src/memory_mcp/storage/core.py) owns the SQLite connection, transaction
boundaries and lazy embedding engine. Domain functions accept the database or a
connection explicitly. [Migrations](../src/memory_mcp/migrations.py) preserve old records
and validate the schema before a connection becomes available.

- [Admission](../src/memory_mcp/storage/memory_crud.py) checks exact identity, stores the vector and links neighbors. [Consolidation](../src/memory_mcp/storage/consolidation.py) rechecks eligibility before deleting duplicates.
- [Scope](../src/memory_mcp/scope.py) constrains candidate queries. [Search](../src/memory_mcp/storage/search.py) ranks results and separates previews from delivery. The [reader](../src/memory_mcp/storage/reader.py) hydrates complete records and tags.
- [Feedback](../src/memory_mcp/storage/feedback.py) accounts for exposures and usage. [Injection tracking](../src/memory_mcp/storage/injection_tracking.py) matches replies to deliveries. [Sessions](../src/memory_mcp/storage/sessions.py) handles episodic conversion.
- [Hot cache](../src/memory_mcp/storage/hot_cache.py) controls promotion and eviction. [Maintenance](../src/memory_mcp/storage/maintenance.py) stages replacement vectors before switching the index.
- [Embeddings](../src/memory_mcp/embeddings.py), [classification](../src/memory_mcp/ml_classification.py) and [scoring](../src/memory_mcp/scoring.py) supply inference and ranking policy. [Formatting](../src/memory_mcp/formatting.py) prepares the results.

See [configuration](../src/memory_mcp/config.py) for defaults and the
[reference](REFERENCE.md) for client options.
