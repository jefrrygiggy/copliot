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

.PHONY: logs-postgres
logs-postgres: ## Tail PostgreSQL logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f postgres

.PHONY: logs-redis
logs-redis: ## Tail Redis logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f redis

.PHONY: logs-rabbitmq
logs-rabbitmq: ## Tail RabbitMQ logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f rabbitmq

.PHONY: logs-es
logs-es: ## Tail Elasticsearch logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f elasticsearch

.PHONY: logs-milvus
logs-milvus: ## Tail Milvus logs
	$(DOCKER_COMPOSE) -f $(COMPOSE_FILE) -p $(PROJECT_NAME) logs -f milvus

# ----------------------------------------------------------------------------
# Health checks
# ----------------------------------------------------------------------------

.PHONY: health
health: ## Check health of all services
	@echo "PostgreSQL..." && docker exec copilot-postgres pg_isready -U copilot
	@echo "Redis..."      && docker exec copilot-redis    redis-cli ping
	@echo "RabbitMQ..."   && docker exec copilot-rabbitmq rabbitmq-diagnostics -q check_running
	@echo "MinIO..."      && docker exec copilot-minio    mc ready local
	@echo "Elasticsearch..." && curl -sf http://localhost:9200/_cluster/health | jq -r '.status'
	@echo "Milvus..."     && curl -sf http://localhost:9091/healthz

# ----------------------------------------------------------------------------
# Initialization
# ----------------------------------------------------------------------------

.PHONY: init-bucket
init-bucket: ## Create MinIO bucket manually
	docker exec copilot-minio mc alias set local http://localhost:9000 minioadmin minioadmin
	docker exec copilot-minio mc mb --ignore-existing local/copilot-documents
	docker exec copilot-minio mc anonymous set download local/copilot-documents

.PHONY: build-es-ik
build-es-ik: ## Build custom Elasticsearch image with IK plugin
	docker build -f docker/Dockerfile.elasticsearch -t copilot-elasticsearch:8.15.0-ik .

.PHONY: psql
psql: ## Open psql shell (PostgreSQL)
	docker exec -it copilot-postgres psql -U copilot -d copilot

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
