# ============================================================================
# Enterprise Knowledge Copilot — Makefile
# ============================================================================

# Detect docker compose command
DOCKER_COMPOSE := $(shell command -v docker-compose 2>/dev/null)
ifeq ($(DOCKER_COMPOSE),)
	DOCKER_COMPOSE := docker compose
endif

COMPOSE_FILE := docker-compose.middleware.yml
PROJECT_NAME := copilot-middleware

# Default
.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help message
	@echo "Enterprise Knowledge Copilot — Middleware Commands"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ----------------------------------------------------------------------------
# Middleware lifecycle
# ----------------------------------------------------------------------------

.PHONY: up
up: ## Start all middleware services in background
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) up -d
	@echo "✓ Middleware started. Run 'make status' to verify."

.PHONY: down
down: ## Stop middleware (keeps volumes)
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) down

.PHONY: clean
clean: ## Stop middleware and REMOVE all data volumes
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) down -v
	@echo "✓ All volumes removed."

.PHONY: restart
restart: down up ## Restart all middleware services

# ----------------------------------------------------------------------------
# Monitoring
# ----------------------------------------------------------------------------

.PHONY: status
status: ## Show status of all services
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) ps

.PHONY: logs
logs: ## Tail logs from all services
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f

.PHONY: logs-mysql
logs-mysql: ## Tail MySQL logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f mysql

.PHONY: logs-redis
logs-redis: ## Tail Redis logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f redis

.PHONY: logs-rabbitmq
logs-rabbitmq: ## Tail RabbitMQ logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f rabbitmq

.PHONY: logs-milvus
logs-milvus: ## Tail Milvus logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f milvus

# ----------------------------------------------------------------------------
# Health checks
# ----------------------------------------------------------------------------

.PHONY: health
health: ## Check health of all services
	@echo "MySQL..."      && docker exec copilot-mysql mysqladmin ping -h localhost -u copilot -pcopilot --silent
	@echo "Redis..."      && docker exec copilot-redis    redis-cli ping
	@echo "RabbitMQ..."   && docker exec copilot-rabbitmq rabbitmq-diagnostics -q check_running
	@echo "MinIO..."      && docker exec copilot-minio    mc ready local
	@echo "Milvus..."     && curl -sf http://localhost:29091/healthz

# ----------------------------------------------------------------------------
# Initialization
# ----------------------------------------------------------------------------

.PHONY: init-bucket
init-bucket: ## Create MinIO bucket manually
	docker exec copilot-minio mc alias set local http://localhost:9000 minioadmin minioadmin
	docker exec copilot-minio mc mb --ignore-existing local/copilot-documents
	docker exec copilot-minio mc anonymous set download local/copilot-documents

.PHONY: mysql
mysql: ## Open MySQL shell
	docker exec -it copilot-mysql mysql -u copilot -pcopilot copilot

.PHONY: redis-cli
redis-cli: ## Open redis-cli shell
	docker exec -it copilot-redis redis-cli

.PHONY: rabbitmq-cli
rabbitmq-cli: ## Open RabbitMQ shell
	docker exec -it copilot-rabbitmq bash

# ----------------------------------------------------------------------------
# Full stack
# ----------------------------------------------------------------------------

.PHONY: app-up
app-up: ## Start middleware + the FastAPI app
	$(DOCKER_COMPOSE) -f docker-compose.yml -p copilot up -d

.PHONY: app-down
app-down: ## Stop full stack
	$(DOCKER_COMPOSE) -f docker-compose.yml -p copilot down

.PHONY: frontend
frontend: ## Start the frontend dev server
	cd frontend && npm run dev

.PHONY: demo-seed
demo-seed: ## Migrate and seed the full DB + MinIO + Milvus demo workspace
	uv run alembic upgrade head
	uv run python scripts/seed_demo.py

.PHONY: demo-seed-db
demo-seed-db: ## Seed relational demo data only (documents stay PROCESSING)
	uv run alembic upgrade head
	uv run python scripts/seed_demo.py --database-only

.PHONY: demo-check
demo-check: ## Validate the demo manifest without contacting infrastructure
	uv run python scripts/seed_demo.py --dry-run

.PHONY: demo-smoke
demo-smoke: ## Verify seeded auth, ACL, dashboard, and gap APIs
	uv run python scripts/demo_smoke.py

.PHONY: demo-smoke-rag
demo-smoke-rag: ## Run the demo smoke test including two paid/slow RAG queries
	uv run python scripts/demo_smoke.py --rag

.PHONY: demo-rag-matrix
demo-rag-matrix: ## Run 11 real RAG fact, citation, and ACL cases
	uv run python scripts/demo_rag_matrix.py

# ----------------------------------------------------------------------------
# Reliable pipeline workers (phase 3: parse -> embed -> index outbox)
# ----------------------------------------------------------------------------

.PHONY: worker
worker: ## Run the consumer worker locally (parse/embed/index consumers)
	uv run python -m copilot.workers.consumer_worker

.PHONY: dispatcher
dispatcher: ## Run the outbox dispatcher worker locally
	uv run python -m copilot.workers.dispatcher_worker

.PHONY: worker-check
worker-check: ## Hermetic validation: both workers import + resolve topology without a network
	uv run python -m copilot.workers.consumer_worker --check
	uv run python -m copilot.workers.dispatcher_worker --check

.PHONY: worker-up
worker-up: ## Start the consumer + dispatcher worker services via compose
	$(DOCKER_COMPOSE) -f docker-compose.yml -p copilot up -d consumer-worker dispatcher-worker

.PHONY: worker-down
worker-down: ## Stop the consumer + dispatcher worker services
	$(DOCKER_COMPOSE) -f docker-compose.yml -p copilot stop consumer-worker dispatcher-worker

.PHONY: worker-logs
worker-logs: ## Tail consumer + dispatcher worker logs
	$(DOCKER_COMPOSE) -f docker-compose.yml -p copilot logs -f consumer-worker dispatcher-worker
