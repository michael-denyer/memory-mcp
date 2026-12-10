FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

WORKDIR /app

# Install uv for fast package management
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv

# Copy project files
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

# Install the package into /app/.venv
RUN uv sync --frozen --no-dev

# Create non-root user and writable data/model cache directories
RUN useradd --create-home --shell /usr/sbin/nologin memory && \
    mkdir -p /home/memory/.memory-mcp /home/memory/.cache/huggingface && \
    chmod 700 /home/memory/.memory-mcp && \
    chown -R memory:memory /home/memory/.memory-mcp /home/memory/.cache

USER memory

# Put the built virtualenv on PATH so the server starts directly without uv overhead
ENV PATH="/app/.venv/bin:$PATH"
ENV MEMORY_MCP_DB_PATH=/home/memory/.memory-mcp/memory.db
ENV HF_HOME=/home/memory/.cache/huggingface

# Run the MCP server
ENTRYPOINT ["memory-mcp"]
