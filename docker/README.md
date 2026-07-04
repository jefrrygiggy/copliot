# Middleware Stack

Self-contained infrastructure for the Enterprise Knowledge Copilot.

## Services

| Service       | Port  | Image                          | Purpose                              |
| ------------- | ----- | ------------------------------ | ------------------------------------ |
| PostgreSQL 16 | 5432  | `postgres:16-alpine`           | OLTP store, user/session/eval data   |
| Redis 7       | 6379  | `redis:7-alpine`               | Session, RAG, embedding cache        |
| RabbitMQ 3.13 | 5672  | `rabbitmq:3.13-management`     | Async document pipeline              |
| RabbitMQ UI   | 15672 | (same image)                   | Queue management dashboard           |
| MinIO         | 9000  | `minio/minio:latest`           | Object storage for raw documents     |
| MinIO Console | 9001  | (same image)                   | Web UI for bucket management         |
| Elasticsearch | 9200  | `elasticsearch:8.15.0`         | Full-text search (BM25)              |
| Kibana        | 5601  | `kibana:8.15.0`                | ES visualization (optional)          |
| Milvus 2.4    | 19530 | `milvusdb/milvus:v2.4.10`      | Vector search (HNSW/IVF)             |
| etcd          | 2379  | `quay.io/coreos/etcd:v3.5.5`   | Milvus metadata store                |

## Quick start

### Option 1 — Docker Compose (Linux/macOS/WSL)

```bash
# Start
docker compose -f docker-compose.middleware.yml up -d

# Check status
docker compose -f docker-compose.middleware.yml ps

# Tail logs
docker compose -f docker-compose.middleware.yml logs -f

# Stop (keeps data)
docker compose -f docker-compose.middleware.yml down

# Stop + wipe all data
docker compose -f docker-compose.middleware.yml down -v
```

### Option 2 — Make (Linux/macOS/WSL/Git Bash)

```bash
make up         # start
make status     # show running services
make health     # health check each service
make logs       # tail all logs
make logs-es    # tail specific service
make psql       # open psql shell
make redis-cli  # open redis-cli
make down       # stop (keeps data)
make clean      # stop + remove volumes
```

### Option 3 — PowerShell (Windows native)

```powershell
.\scripts\start-middleware.ps1 up
.\scripts\start-middleware.ps1 status
.\scripts\start-middleware.ps1 health
.\scripts\start-middleware.ps1 logs
.\scripts\start-middleware.ps1 down
.\scripts\start-middleware.ps1 reset   # wipe data
```

## Default credentials

| Service       | Username | Password   | Notes                       |
| ------------- | -------- | ---------- | --------------------------- |
| PostgreSQL    | `copilot`| `copilot`  | DB: `copilot`               |
| Redis         | —        | —          | No auth (loopback only)     |
| RabbitMQ      | `copilot`| `copilot`  | Vhost: `/`                  |
| MinIO         | `minioadmin` | `minioadmin` | Console: `:9001`         |

## Web UIs

- **RabbitMQ**: <http://localhost:15672>
- **MinIO**: <http://localhost:9001>
- **Kibana**: <http://localhost:5601>
- **Milvus**: gRPC only on `:19530` (use Attu or pymilvus)

## Verifying from the host

```bash
# PostgreSQL
psql postgresql://copilot:copilot@localhost:5432/copilot -c "SELECT 1;"

# Redis
redis-cli ping          # → PONG

# RabbitMQ
curl -u copilot:copilot http://localhost:15672/api/overview

# MinIO
mc alias set local http://localhost:9000 minioadmin minioadmin
mc ls local/

# Elasticsearch
curl http://localhost:9200
curl http://localhost:9200/_cluster/health

# Milvus
python -c "from pymilvus import connections; connections.connect(host='localhost', port='19530'); print('ok')"
```

## Enabling the IK analyzer (Chinese-friendly)

The base `elasticsearch:8.15.0` image does **not** include the IK plugin. To use `ik_max_word` / `ik_smart` analyzers:

```bash
# 1. Build the custom image
make build-es-ik
# or
docker build -f docker/Dockerfile.elasticsearch -t copilot-elasticsearch:8.15.0-ik .

# 2. Edit docker-compose.middleware.yml — replace the `image:` line under elasticsearch:
#    image: copilot-elasticsearch:8.15.0-ik

# 3. Restart
docker compose -f docker-compose.middleware.yml up -d elasticsearch
```

Verify:

```bash
curl http://localhost:9200/_cat/plugins
# → copilot-elasticsearch analysis-ik 8.15.0
```

## Volumes

All data is persisted in named volumes. List them:

```bash
docker volume ls | grep copilot
```

Wipe everything:

```bash
docker compose -f docker-compose.middleware.yml down -v
# or
make clean
```

## Network

All services join the `copilot-net` bridge network. From the FastAPI app container you can refer to services by name:

```python
DATABASE_URL = "postgresql+asyncpg://copilot:copilot@postgres:5432/copilot"
REDIS_URL    = "redis://redis:6379/0"
RABBITMQ_URL = "amqp://copilot:copilot@rabbitmq:5672/"
MINIO_ENDPOINT = "minio:9000"
ELASTICSEARCH_URL = "http://elasticsearch:9200"
MILVUS_HOST = "milvus"
```

When running the app **on the host** (not in Docker), use `localhost` instead.

## Resource requirements

| Service       | RAM       | Disk    |
| ------------- | --------- | ------- |
| PostgreSQL    | 256 MB    | 1 GB+   |
| Redis         | 256 MB    | 100 MB  |
| RabbitMQ      | 512 MB    | 500 MB  |
| MinIO         | 512 MB    | 1 GB+   |
| Elasticsearch | 1 GB      | 2 GB+   |
| Milvus + etcd | 1.5 GB    | 2 GB+   |
| **Total**     | **~4 GB** | **~7 GB+** |

> **Tip:** On Windows/macOS with Docker Desktop, ensure the VM has at least **6 GB** allocated.
