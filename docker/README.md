# Middleware Stack

The local stack contains only infrastructure required by the current implementation. Elasticsearch and Kibana were removed; lexical retrieval now uses `rank_bm25` + `jieba` over MySQL `document_chunks`.

## Services and host ports

| Service | Host port | Purpose |
|---|---:|---|
| MySQL 8.4 | 23306 | Source of truth, chunks, outbox, application data |
| Redis 7 | 26379 | Session, RAG and embedding cache |
| RabbitMQ 3.13 | 25672 / 25673 | AMQP / management UI |
| MinIO | 29000 / 29001 | S3 API / console for source documents |
| Milvus 2.4 | 29530 / 29091 | Vector gRPC / health endpoint |
| etcd | internal | Milvus metadata |
| MinIO for Milvus | internal | Milvus object storage |

## Start and verify

```powershell
docker compose -f docker-compose.middleware.yml -p copilot-middleware up -d
docker compose -f docker-compose.middleware.yml -p copilot-middleware ps
./scripts/start-middleware.ps1 health
```

Linux/macOS/WSL can use `make up`, `make status`, and `make health`.

Web consoles:

- RabbitMQ: <http://localhost:25673> (`copilot` / `copilot`)
- MinIO: <http://localhost:29001> (`minioadmin` / `minioadmin`)
- Milvus health: <http://localhost:29091/healthz>

These are local demo credentials. Production deployments must use a secret manager, network isolation and rotated credentials.

## Stop

```powershell
# Keep volumes
docker compose -f docker-compose.middleware.yml -p copilot-middleware down

# Destructive: remove the stack's data volumes
docker compose -f docker-compose.middleware.yml -p copilot-middleware down -v
```

## Application connection values

For an application running on the host, copy `.env.example` to `.env`; it already uses the shifted host ports. A container on `copilot-net` instead uses service names and internal ports such as `mysql:3306`, `redis:6379`, `rabbitmq:5672`, `minio:9000` and `milvus:19530`.

See [START.md](../START.md) for the complete application flow and [INTERVIEW_GUIDE.md](../docs/INTERVIEW_GUIDE.md) for seeded demo setup.
