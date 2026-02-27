# =====================================================================
# Multi-stage Dockerfile for Legal/Financial Auditor
#
# Stage 1 (builder): installs all Python dependencies with uv
# Stage 2 (production): minimal runtime image, non-root user
# =====================================================================

# ---- Stage 1: Builder ----
FROM --platform=linux/arm64 python:3.11-slim AS builder

WORKDIR /app

# Install uv (fast Python package manager)
RUN pip install --no-cache-dir uv==0.4.18

# Copy dependency manifests first (Docker layer cache)
COPY pyproject.toml README.md ./

# Install all production dependencies into .venv
# --no-dev excludes development tools (pytest, ruff, mypy)
RUN uv venv /app/.venv && \
    uv sync --no-dev --no-cache

# Copy source code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/ ./data/


# ---- Stage 2: Production ----
FROM --platform=linux/arm64 python:3.11-slim AS production

# Security: create non-root user
RUN groupadd -r auditor && \
    useradd -r -g auditor -d /app -s /sbin/nologin auditor

WORKDIR /app

# Install system dependencies needed at runtime
# - curl: for Docker HEALTHCHECK
# - libmagic1: for python-magic MIME detection
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder --chown=auditor:auditor /app/.venv /app/.venv
COPY --from=builder --chown=auditor:auditor /app/src /app/src
COPY --from=builder --chown=auditor:auditor /app/scripts /app/scripts
COPY --from=builder --chown=auditor:auditor /app/data /app/data

# Activate virtual environment
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Create upload directory and set ownership
RUN mkdir -p /tmp/auditor_uploads && \
    chown auditor:auditor /tmp/auditor_uploads

USER auditor

EXPOSE 8000

# Entry point: uvicorn with structured logging (structlog handles all logging)
CMD ["uvicorn", \
     "auditor.api.app:create_app", \
     "--factory", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "warning", \
     "--no-access-log"]
