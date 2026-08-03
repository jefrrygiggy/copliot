FROM python:3.12-slim AS base
WORKDIR /app

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# --- Dependency stage ---
FROM base AS deps
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev || uv sync --no-dev

# --- Runtime stage ---
FROM base AS runtime
COPY --from=deps /app/.venv /app/.venv
COPY src/ src/
COPY migrations/ migrations/
COPY alembic.ini ./
COPY docker-entrypoint.sh ./

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -sf http://localhost:8000/health/ready || exit 1

ENTRYPOINT ["/bin/sh", "./docker-entrypoint.sh"]
CMD ["uvicorn", "copilot.main:app", "--host", "0.0.0.0", "--port", "8000"]
