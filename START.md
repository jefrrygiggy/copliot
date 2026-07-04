# 启动整个项目 / Starting the Full Project

> 中文版流程见下方，英文版在后面。

---

## 中文版

### 一次性准备

1. **安装依赖工具**
   - Docker Desktop（含 Docker Compose）
   - Python 3.12+
   - Node.js 18+ / npm
   - `uv` (Python 包管理): `pip install uv`

2. **克隆并进入项目**
   ```bash
   cd "C:\Users\fan\OneDrive\Desktop\vibecoding"
   ```

3. **配置环境变量**
   ```bash
   cp .env.example .env
   # 编辑 .env，至少填入 OPENAI_API_KEY
   notepad .env          # Windows
   ```

4. **安装 Python 依赖**
   ```bash
   uv sync
   ```

5. **安装前端依赖**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

### 启动顺序（3 个终端 / 3 个服务）

#### 终端 1 — 启动中间件

```bash
# Windows PowerShell
.\scripts\start-middleware.ps1 up
.\scripts\start-middleware.ps1 health

# 或 Linux/macOS/WSL
make up
make health
```

等待所有服务 healthy（首次启动约 1-2 分钟）。

#### 终端 2 — 启动后端

```bash
# 数据库迁移（首次启动必须）
uv run alembic upgrade head

# 启动 FastAPI
uv run uvicorn copilot.main:app --reload --host 0.0.0.0 --port 8000
```

后端运行在 http://localhost:8000

API 文档：<http://localhost:8000/docs>

#### 终端 3 — 启动前端

```bash
cd frontend
npm run dev
```

前端运行在 <http://localhost:5173>

### 验证一切就绪

| 地址 | 应该看到 |
|------|---------|
| <http://localhost:8000/health> | `{"status":"ok"}` |
| <http://localhost:8000/docs>    | Swagger UI |
| <http://localhost:5173>         | Copilot 登录页 |
| <http://localhost:9001>         | MinIO 控制台 (minioadmin / minioadmin) |
| <http://localhost:15672>        | RabbitMQ 控制台 (copilot / copilot) |
| <http://localhost:5601>         | Kibana |

### 创建第一个用户

打开 <http://localhost:5173> → 点击 "Sign Up"（或调用 API）：

```bash
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","email":"admin@example.com","password":"admin123"}'
```

然后用 `admin / admin123` 登录。

### 停止一切

```bash
# 停止中间件（保留数据）
.\scripts\start-middleware.ps1 down

# 完全重置（删除所有数据）
.\scripts\start-middleware.ps1 reset
```

Ctrl+C 停止后端和前端。

---

## English

### One-time setup

1. **Install prerequisites**
   - Docker Desktop (with Compose)
   - Python 3.12+
   - Node.js 18+ / npm
   - `uv`: `pip install uv`

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env — at minimum set OPENAI_API_KEY
   ```

3. **Install Python deps**
   ```bash
   uv sync
   ```

4. **Install frontend deps**
   ```bash
   cd frontend && npm install && cd ..
   ```

### Start order (3 terminals)

**Terminal 1 — Middleware**
```bash
docker compose -f docker-compose.middleware.yml up -d
docker compose -f docker-compose.middleware.yml ps
```

**Terminal 2 — Backend**
```bash
uv run alembic upgrade head   # first time only
uv run uvicorn copilot.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 3 — Frontend**
```bash
cd frontend
npm run dev
```

### Verify

| URL | Expected |
|-----|----------|
| <http://localhost:8000/health> | `{"status":"ok"}` |
| <http://localhost:8000/docs>   | Swagger UI |
| <http://localhost:5173>        | Copilot login |
| <http://localhost:9001>        | MinIO console |
| <http://localhost:15672>       | RabbitMQ console |

### Stop

```bash
docker compose -f docker-compose.middleware.yml down    # keep data
docker compose -f docker-compose.middleware.yml down -v # wipe data
```

Ctrl+C to stop backend and frontend.

---

## 常见问题 / Troubleshooting

| 现象 | 解决 |
|------|------|
| 端口被占用 | `netstat -ano | findstr :5432` 找占用进程，结束它 |
| ES 启动慢 | 首次启动需要 30-60s 加载 + 健康检查 |
| Milvus 连接失败 | 确认 etcd 和 minio-milvus 都 healthy |
| 前端 401 | 后端没启动，或 JWT 过期，重新登录 |
| `OPENAI_API_KEY` 错误 | 检查 `.env` 文件并重启后端 |
| 中文检索不工作 | 构建并启用 ES IK 镜像：`make build-es-ik` |
| Docker 内存不足 | Docker Desktop → Settings → Resources → Memory ≥ 6 GB |

## 端口汇总

| 端口 | 服务 |
|------|------|
| 5173 | 前端 (Vite dev) |
| 8000 | 后端 (FastAPI) |
| 5432 | PostgreSQL |
| 6379 | Redis |
| 5672 | RabbitMQ AMQP |
| 15672 | RabbitMQ UI |
| 9000 | MinIO S3 |
| 9001 | MinIO Console |
| 9200 | Elasticsearch |
| 5601 | Kibana |
| 19530 | Milvus gRPC |
| 9091 | Milvus HTTP |
| 2379 | etcd |
