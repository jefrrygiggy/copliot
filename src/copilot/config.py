from pydantic_settings import BaseSettings, SettingsConfigDict, PydanticBaseSettingsSource


class Settings(BaseSettings):
    # env_file values take priority over shell env vars so that the
    # project's .env is authoritative (shell env vars can leak from other
    # projects on a developer's machine).
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Order: explicit init > .env > shell env > file secrets
        return (init_settings, dotenv_settings, env_settings, file_secret_settings)

    # App
    APP_NAME: str = "Enterprise Knowledge Copilot"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://copilot:copilot@localhost:5432/copilot"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # RabbitMQ
    RABBITMQ_URL: str = "amqp://copilot:copilot@localhost:5672/"

    # MinIO
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_BUCKET: str = "documents"
    MINIO_SECURE: bool = False

    # Elasticsearch
    ELASTICSEARCH_URL: str = "http://localhost:9200"

    # Milvus
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION: str = "document_chunks"

    # RAG engine selection
    RAG_ENGINE: str = "langgraph"  # "langgraph" or "llamaindex"

    # Worker startup
    ENABLE_RABBITMQ_CONSUMERS: bool = False

    # LLM (Tencent lkeap — Anthropic-compatible, hosts Hunyuan models)
    # Set LLM_PROVIDER=anthropic to use ChatAnthropic with a custom base_url.
    # Tencent lkeap exposes Hunyuan (e.g. hy3-preview) via the Anthropic
    # protocol at /plan/anthropic.
    LLM_PROVIDER: str = "anthropic"  # "anthropic" or "openai"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o"
    OPENAI_BASE_URL: str | None = None
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "hy3-preview"
    ANTHROPIC_BASE_URL: str = "https://api.lkeap.cloud.tencent.com/plan/anthropic"

    # Embedding (BGE)
    EMBEDDING_MODEL: str = "BAAI/bge-large-zh-v1.5"
    EMBEDDING_DIMENSION: int = 1024
    # Remote BGE serving. When set, embeddings/reranking are served by an HTTP
    # model service (e.g. on a GPU/CPU server) instead of loading models in the
    # backend process. Empty => load locally via HuggingFaceEmbeddings.
    EMBEDDING_SERVICE_URL: str | None = None
    RERANK_SERVICE_URL: str | None = None

    # JWT
    JWT_SECRET_KEY: str = "change-me-in-production"

    # LangSmith tracing (optional — LangChain auto-detects these env vars)
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "copilot"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # --- RAG Degradation Settings ---
    RAG_DEGRADATION_ENABLED: bool = True
    RERANK_TIMEOUT_SECONDS: float = 5.0
    LLM_MAX_RETRIES: int = 2
    CONTEXT_TRIM_RATIO: float = 0.5
    FALLBACK_MODEL: str | None = None
    CONTEXT_MAX_TOKENS: int = 3000
    RETRIEVAL_TIMEOUT_SECONDS: float = 10.0


settings = Settings()
