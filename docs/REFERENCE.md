# Reference

Complete API and configuration reference for Memory MCP.

## Slash Commands

With the Claude Code plugin (`claude plugins add michael-denyer/memory-mcp`), these commands are available:

| Command | Description |
|---------|-------------|
| `/memory-mcp:remember` | Store a memory interactively |
| `/memory-mcp:recall` | Search memories by query |
| `/memory-mcp:hot-cache` | View and manage hot cache |
| `/memory-mcp:stats` | Show memory statistics |
| `/memory-mcp:bootstrap` | Seed from project docs |
| `/memory-mcp:link` | Connect related memories |
| `/memory-mcp:list` | Browse all memories |
| `/memory-mcp:forget` | Delete a memory |
| `/memory-mcp:maintenance` | Run database maintenance |
| `/memory-mcp:session` | Manage session context |

## Tools

The table lists all parameters. The MCP tool schemas specify required fields and defaults.
Use the same client session ID on each request that accepts one, including feedback.

| Tool and parameters | Purpose |
| --- | --- |
| `remember(content, memory_type, tags, category, session_id)` | Store a fact or update the matching exact record. |
| `recall(query, mode, limit, threshold, memory_type, include_related, session_id, expand_relations)` | Rank and deliver visible memories. |
| `forget(memory_id)` | Delete one memory. |
| `update_memory(memory_id, content, tags, category, memory_type)` | Edit one memory in place. |
| `list_memories(limit, offset, memory_type, tag, category, include_all_projects)` | Browse stored records. |
| `memory_stats()` | Report storage statistics. |
| `hot_cache_status()` | Inspect promoted records and metrics. |
| `promote(memory_id)` | Add a record to the promoted set. |
| `demote(memory_id)` | Remove it from the promoted set. |
| `pin(memory_id)` | Protect a record from automatic eviction. |
| `unpin(memory_id)` | Allow automatic eviction. |
| `bootstrap_project(root_path, file_patterns, promote_to_hot, memory_type, tags)` | Import documents within the selected project. |
| `link_memories(from_memory_id, to_memory_id, relation_type)` | Create a relationship. |
| `get_related_memories(memory_id, relation_type, direction)` | Inspect relationships. |
| `mark_memory_used(memory_id, feedback, session_id)` | Credit a delivery in this session. |
| `end_session(session_id, promote_top, promote_type)` | End a session and optionally convert episodic memories. |
| `db_maintenance()` | Maintain the database and hot cache. |

Relationships can be `relates_to`, `depends_on`, `supersedes`, `refines`,
`contradicts`, `elaborates` or `mentions`. Similarity alone cannot establish a contradiction.

## Memory Types

| Type | Use for |
|------|---------|
| `project` | Architecture, conventions, tech stack |
| `pattern` | Reusable code patterns, commands |
| `reference` | API docs, external references |
| `conversation` | Facts from discussions |
| `episodic` | Session-bound short-term context (auto-expires after 7 days) |

## Confidence Gating

Recall results include confidence levels based on semantic similarity:

| Confidence | Similarity | Recommended action |
|------------|------------|-------------------|
| **high** | > 0.85 | Use directly |
| **medium** | 0.70 - 0.85 | Verify context |
| **low** | < 0.70 | Reason from scratch |

## Configuration

Environment variables (prefix `MEMORY_MCP_`):

### Core Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_PATH` | `~/.memory-mcp/memory.db` | SQLite database location |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `EMBEDDING_BACKEND` | `auto` | `auto`, `mlx`, or `sentence-transformers` |

### Promoted Memories

| Variable | Default | Description |
|----------|---------|-------------|
| `PROMOTED_MAX_ITEMS` | `20` | Maximum items in promoted memories |
| `PROMOTION_THRESHOLD` | `3` | Access count for auto-promotion |
| `DEMOTION_DAYS` | `14` | Days without access before demotion |
| `AUTO_PROMOTE` | `true` | Enable automatic promotion |
| `AUTO_DEMOTE` | `true` | Enable automatic demotion |

### Retrieval

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_RECALL_LIMIT` | `5` | Default results per recall |
| `DEFAULT_CONFIDENCE_THRESHOLD` | `0.7` | Minimum similarity for results |
| `HIGH_CONFIDENCE_THRESHOLD` | `0.85` | Threshold for "high" confidence |
| `RECALL_EXPAND_RELATIONS` | `false` | Enable multi-hop recall via knowledge graph |

### Salience & Promotion

| Variable | Default | Description |
|----------|---------|-------------|
| `SALIENCE_PROMOTION_THRESHOLD` | `0.5` | Minimum salience score for auto-promotion |
| `SALIENCE_IMPORTANCE_WEIGHT` | `0.25` | Weight for importance in salience |
| `SALIENCE_TRUST_WEIGHT` | `0.25` | Weight for trust in salience |
| `SALIENCE_ACCESS_WEIGHT` | `0.25` | Weight for access count in salience |
| `SALIENCE_RECENCY_WEIGHT` | `0.25` | Weight for recency in salience |

### Episodic Memory

| Variable | Default | Description |
|----------|---------|-------------|
| `EPISODIC_PROMOTE_TOP_N` | `3` | Top N episodic memories to promote on session end |
| `EPISODIC_PROMOTE_THRESHOLD` | `0.6` | Minimum salience for episodic promotion |
| `RETENTION_EPISODIC_DAYS` | `7` | Days to retain episodic memories |

### Hot Cache

| Variable | Default | Description |
|----------|---------|-------------|
| `HOT_CACHE_ENABLED` | `true` | Enable memory://hot-cache resource |
| `HOT_CACHE_MAX_ITEMS` | `10` | Maximum items in hot cache |

### Project Awareness

| Variable | Default | Description |
|----------|---------|-------------|
| `PROJECT_AWARENESS_ENABLED` | `true` | Auto-detect git project for memories |
| `PROJECT_FILTER_RECALL` | `true` | Filter recall to current project |
| `PROJECT_FILTER_HOT_CACHE` | `true` | Filter hot cache/promoted to current project |
| `PROJECT_INCLUDE_GLOBAL` | `true` | Include global memories with project |

## MCP Resources

The server exposes MCP resources for instant memory access:

### Hot Cache (`memory://hot-cache`)

Session-aware active memory context (Engram-inspired). Provides contextually relevant memories:

1. Recently recalled memories (that were actually used)
2. Predicted next memories (from access pattern learning)
3. Top salience promoted items (to fill remaining slots)

Focused context (~10 items) designed for active work.

### Promoted Memories (`memory://promoted-memories`)

When auto-bootstrap is enabled, an empty promoted set can be seeded from project docs. Contents available via MCP resource (disabled by default).

- Memories auto-promoted after 3+ uses appear here
- Keeps system prompts lean (~20 items max)
- Enable injection with `MEMORY_MCP_PROMOTED_RESOURCE_ENABLED=true`

### Project Context (`memory://project-context`)

Shows the current project (detected from git) and its associated memories:

- Project ID (e.g., `github/owner/repo`)
- Project-specific promoted memories
- Useful for debugging project awareness

## Injected-Memory Usage Tracking

When a reply contains distinctive tokens from memories delivered in the same session and project, `log-response` automatically marks those memories as "used" for helpfulness tracking.

Distinctive tokens are:

- **Identifiers** (CamelCase, snake_case, kebab-case with 2+ segments)
- **Paths** (`/path/to/file`, `src/module`)
- **Versions** (`v1.2.3`, `python3.10`)
- **URLs** and domain names

The heuristic is deliberately conservative — false positives hurt more than missed matches.

## CLI Commands

```bash
# Store memories from project docs
memory-mcp-cli bootstrap

# Bootstrap from specific directory
memory-mcp-cli bootstrap -r /path/to/project

# Seed from a file
memory-mcp-cli seed ~/project/CLAUDE.md -t project --promote

# Consolidate similar memories
memory-mcp-cli consolidate --dry-run
memory-mcp-cli consolidate

# Show memory system status
memory-mcp-cli status

# Launch web dashboard
memory-mcp-cli dashboard
```

## Multi-Client Setup

Memory MCP works with any MCP-compatible client (Claude Code, Codex, etc.).

### Shared Memory (Recommended)

Both clients share the same database - memories learned in one are available in the other:

**Claude Code** (`~/.claude.json`):

```json
{
  "mcpServers": {
    "memory": {
      "command": "memory-mcp"
    }
  }
}
```

### Separate Memory per Client

Use different database paths via `MEMORY_MCP_DB_PATH` environment variable:

```json
{
  "mcpServers": {
    "memory": {
      "command": "memory-mcp",
      "env": {
        "MEMORY_MCP_DB_PATH": "~/.memory-mcp/claude.db"
      }
    }
  }
}
```
