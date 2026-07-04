#!/bin/sh
# Docker entrypoint: run migrations then start the app
set -e

echo "Running database migrations..."
uv run alembic upgrade head || echo "Migrations skipped (none yet)"

echo "Starting FastAPI application..."
exec "$@"
