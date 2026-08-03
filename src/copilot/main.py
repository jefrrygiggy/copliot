import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.responses import Response as StarletteResponse

from copilot.config import settings
from copilot.domain.auth.exceptions import (
    InvalidCredentialsError,
    InvalidTokenError,
    TokenExpiredError,
    UserAlreadyExistsError,
)
from copilot.domain.chat.exceptions import SessionNotFoundError
from copilot.domain.document.exceptions import (
    DocumentNotFoundError,
    DocumentUploadError,
    InvalidFileTypeError,
    StorageError,
)
from copilot.domain.knowledge_gap.exceptions import GapNotFoundError, GapWorkflowError
from copilot.infrastructure.database.connection import engine as db_engine
from copilot.interfaces.agent_approvals.router import router as agent_approvals_router
from copilot.interfaces.auth.router import router as auth_router
from copilot.interfaces.chat.router import router as chat_router
from copilot.interfaces.documents.router import router as documents_router
from copilot.interfaces.evaluation.router import router as evaluation_router
from copilot.interfaces.gaps.router import router as gaps_router
from copilot.interfaces.health.router import router as health_router
from copilot.interfaces.mcp.router import router as mcp_router
from copilot.interfaces.middleware import ErrorHandlerMiddleware, LoggingMiddleware
from copilot.interfaces.rag.router import router as rag_router
from copilot.interfaces.settings.router import router as settings_router
from copilot.interfaces.users.router import router as users_router

logger = logging.getLogger("copilot.startup")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Startup
    consumer_tasks: list[asyncio.Task] = []

    # --- JWT secret key validation ---
    _jwt_key = settings.JWT_SECRET_KEY
    _is_weak = "change-me" in _jwt_key.lower() or "dev-secret" in _jwt_key.lower() or len(_jwt_key) < 32
    if _is_weak:
        if settings.DEBUG:
            logger.warning(
                "JWT_SECRET_KEY is a weak/default value. "
                "This is acceptable in DEBUG mode but MUST be changed in production."
            )
        else:
            raise RuntimeError(
                "JWT_SECRET_KEY is a weak/default value. "
                "Set a strong random key (>=32 chars) before running in production."
            )

    # Configure LangSmith tracing env vars (LangChain auto-detects these)
    import os

    if settings.LANGCHAIN_TRACING_V2:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
        os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
        if settings.LANGCHAIN_API_KEY:
            os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY

    try:
        from copilot.infrastructure.redis.client import redis_client

        await redis_client.connect()
    except Exception:
        pass

    from copilot.agent.tools import register_builtin_tools
    from copilot.multi_agent.orchestrator import initialize_multi_agent_checkpointer
    from copilot.rag.graph import initialize_rag_checkpointer

    register_builtin_tools()
    await initialize_rag_checkpointer(settings.REDIS_URL)
    await initialize_multi_agent_checkpointer(settings.REDIS_URL)

    # Do heavyweight local initialization before the service becomes ready so
    # the first concurrent user requests do not absorb graph compilation,
    # tokenizer setup and Milvus client startup.
    if (settings.RAG_ENGINE or "langgraph").lower() == "langgraph":
        try:
            from copilot.rag.engines import get_rag_engine

            rag_engine = get_rag_engine()
            prepare = getattr(rag_engine, "prepare", None)
            if prepare is not None:
                await prepare()
        except Exception:
            # Readiness reports the unavailable dependency; startup remains
            # degradation-tolerant so BM25-only mode can still serve queries.
            logger.warning("RAG warmup degraded; continuing startup", exc_info=True)

    if settings.ENABLE_RABBITMQ_CONSUMERS:
        from copilot.infrastructure.rabbitmq.consumers.embedding import EmbeddingConsumer
        from copilot.infrastructure.rabbitmq.consumers.index import IndexConsumer
        from copilot.infrastructure.rabbitmq.consumers.knowledge_gap import (
            KnowledgeGapReevaluationConsumer,
        )
        from copilot.infrastructure.rabbitmq.consumers.parse import DocumentParseConsumer

        consumer_tasks = [
            asyncio.create_task(DocumentParseConsumer().start()),
            asyncio.create_task(EmbeddingConsumer().start()),
            asyncio.create_task(IndexConsumer().start()),
            asyncio.create_task(KnowledgeGapReevaluationConsumer().start()),
        ]

    try:
        yield
    finally:
        for task in consumer_tasks:
            task.cancel()
        if consumer_tasks:
            await asyncio.gather(*consumer_tasks, return_exceptions=True)
        try:
            from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

            await rabbitmq_publisher.close()
        except Exception:
            pass
        try:
            from copilot.infrastructure.redis.client import redis_client

            await redis_client.close()
        except Exception:
            pass
        try:
            from copilot.multi_agent.orchestrator import close_multi_agent_checkpointer
            from copilot.rag.graph import close_rag_checkpointer

            await close_multi_agent_checkpointer()
            await close_rag_checkpointer()
        except Exception:
            pass
        # Shutdown
        await db_engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

# Allowed browser origins parsed from CORS_ORIGINS. With allow_credentials=True
# the browser rejects "*" origins, so each entry must be explicit.
_CORS_ORIGINS = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]


@app.options("/{path:path}")
async def options_handler(request: Request):
    origin = request.headers.get("origin", "")
    resp = StarletteResponse(status_code=200)
    if origin in _CORS_ORIGINS:
        resp.headers["access-control-allow-origin"] = origin
        resp.headers["access-control-allow-methods"] = "*"
        resp.headers["access-control-allow-headers"] = "*"
        resp.headers["access-control-allow-credentials"] = "true"
    return resp


# --- CORS (must be first so it runs last/outermost) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Middlewares (applied in reverse order — last added runs first) ---
app.add_middleware(ErrorHandlerMiddleware)
app.add_middleware(LoggingMiddleware)


# --- Exception handlers for domain errors ---
@app.exception_handler(UserAlreadyExistsError)
async def user_already_exists_handler(request: Request, exc: UserAlreadyExistsError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(InvalidCredentialsError)
async def invalid_credentials_handler(request: Request, exc: InvalidCredentialsError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(InvalidTokenError)
async def invalid_token_handler(request: Request, exc: InvalidTokenError) -> JSONResponse:
    return JSONResponse(status_code=401, content={"detail": str(exc)})


@app.exception_handler(TokenExpiredError)
async def token_expired_handler(request: Request, exc: TokenExpiredError) -> JSONResponse:
    return JSONResponse(status_code=401, content={"detail": str(exc)})


@app.exception_handler(DocumentNotFoundError)
async def document_not_found_handler(request: Request, exc: DocumentNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(InvalidFileTypeError)
async def invalid_file_type_handler(request: Request, exc: InvalidFileTypeError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(StorageError)
async def storage_error_handler(request: Request, exc: StorageError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(DocumentUploadError)
async def document_upload_error_handler(request: Request, exc: DocumentUploadError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(SessionNotFoundError)
async def session_not_found_handler(request: Request, exc: SessionNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(GapNotFoundError)
async def gap_not_found_handler(request: Request, exc: GapNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(GapWorkflowError)
async def gap_workflow_handler(request: Request, exc: GapWorkflowError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


# --- Routes ---
app.include_router(health_router, tags=["Health"])
app.include_router(auth_router, prefix="/api/v1")
app.include_router(agent_approvals_router, prefix="/api/v1")
app.include_router(users_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(rag_router, prefix="/api/v1")
app.include_router(gaps_router, prefix="/api/v1")
app.include_router(evaluation_router, prefix="/api/v1")
app.include_router(mcp_router, prefix="/api/v1")
app.include_router(settings_router, prefix="/api/v1")


# --- Prometheus metrics (optional) ---
try:
    from prometheus_fastapi_instrumentator import Instrumentator

    # Import custom RAG metrics so they are registered with prometheus_client
    # before the /metrics endpoint is scraped.
    import copilot.infrastructure.monitoring.metrics  # noqa: F401

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except Exception:
    # prometheus_fastapi_instrumentator not installed — skip silently
    pass
