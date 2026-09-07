from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Deployment environment variables override local dotenv defaults. This is
    # the conventional and safe precedence for containers and secret stores.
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
        # Order: explicit init > shell env > .env > file secrets
        return (init_settings, env_settings, dotenv_settings, file_secret_settings)

    # App
    APP_NAME: str = "Enterprise Knowledge Copilot"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str = "mysql+asyncmy://copilot:copilot@localhost:3306/copilot?charset=utf8mb4"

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

    # Upload limits. The maximum accepted upload size in bytes. Validated
    # BEFORE any storage write or DB insert (see
    # copilot.application.document.validation) using a stream-bounded read so an
    # unbounded file is never pulled into memory. 50 MiB default; override via
    # env. A hard cap is enforced in the validation module so a misconfigured
    # huge value cannot disable the guard.
    MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024

    # Milvus
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION: str = "document_chunks"
    # LlamaIndex-native Milvus collection. The legacy ``document_chunks``
    # collection has a hand-rolled schema that LlamaIndex's MilvusVectorStore
    # cannot read/write; ingestion now writes to this v2 collection so old data
    # is left intact and migratable. ``MIGRATE_MILVUS_V2`` gates reindexing.
    LLAMAINDEX_MILVUS_COLLECTION: str = "document_chunks_v2"
    # Parent (section-level) chunks live in their own collection so the dense
    # leg can run a separate parent query without touching the serving child
    # schema. Parent vectors are the normalized mean of their children's
    # embeddings (BGE's 512-token window cannot embed a 1000-token parent).
    LLAMAINDEX_MILVUS_PARENT_COLLECTION: str = "document_chunks_parents_v2"
    # How many parent (section-level) chunks the dense leg may recall per query.
    RETRIEVAL_PARENT_TOP_K: int = 4

    # Elasticsearch: the lexical (BM25-scored inverted index) leg of hybrid
    # retrieval. Restored 2026-08-28 replacing the in-process rank_bm25 fit —
    # an ES index stores every chunk once with query-time ACL/version filters,
    # instead of fitting one BM25Okapi per ACL scope over the whole corpus.
    ELASTICSEARCH_URL: str = "http://localhost:9200"
    ELASTICSEARCH_INDEX: str = "copilot_chunks"
    # Analyzer for chunk_text. "cjk" is bundled with ES (bigram CJK) and needs
    # no plugin; "ik_max_word"/"ik_smart" require the analysis-ik plugin (better
    # Chinese recall) via a custom image.
    ELASTICSEARCH_ANALYZER: str = "cjk"
    # How many parent (section-level) chunks the lexical leg may recall per
    # query on top of the child window.
    ELASTICSEARCH_PARENT_TOP_K: int = 4

    # Structure-first, tokenizer-aware chunking. Headings/paragraphs/lists/
    # tables are preserved as elements; only an oversized atomic element is
    # split with overlap. Child chunks stay below BGE's 512-token input limit
    # and are embedded, while larger parent chunks are MySQL-only context.
    CHUNKING_STRATEGY: str = "heading_aware_parent_child"
    PARENT_CHUNK_SIZE: int = 1000
    CHILD_CHUNK_SIZE: int = 360
    CHILD_CHUNK_HARD_MAX: int = 480
    CHILD_CHUNK_OVERLAP: int = 60
    PDF_LAYOUT_PARSER_ENABLED: bool = True
    CHUNK_TOKENIZER: str = "BAAI/bge-large-zh-v1.5"
    SEMANTIC_BOUNDARY_THRESHOLD: float = 0.12
    SEMANTIC_MIN_CHUNK_SIZE: int = 240

    # RAG engine selection
    RAG_ENGINE: str = "multi_agent"  # "multi_agent" | "langgraph"

    # Hybrid retrieval ablation switch. Production is always hybrid
    # (Milvus dense + in-process BM25, RRF-fused) - "Never use vector search only"
    # (CLAUDE.md). This flag exists ONLY for the quant-eval ablation that
    # justifies that decision: set false to run dense-only (Milvus, raw
    # cosine, no BM25 leg, no RRF) and measure the hybrid+RRF lift on
    # MRR@K/NDCG@K. It must never be false in a deployed environment.
    HYBRID_RETRIEVAL_ENABLED: bool = True

    # Worker startup
    ENABLE_RABBITMQ_CONSUMERS: bool = False

    # --- Reliable pipeline (phase 3: parse -> embed -> index outbox) ---
    # These were read defensively via getattr(settings, ..., default) by the
    # consumers / dispatcher / worker runtime so the workers ran before the
    # canonical attributes landed. They are now first-class typed settings so
    # the contract values are observable and overridable via .env.
    # Bounded consumer prefetch (no unbounded channel buffering).
    RABBITMQ_PREFETCH_COUNT: int = 1
    # Max handler attempts before a poison message is nacked(requeue=False) to
    # the DLQ via the queue's x-dead-letter-exchange args.
    MAX_CONSUMER_ATTEMPTS: int = 3
    # Consumer-side bounded exponential backoff: min(base * 2**attempt, cap).
    CONSUMER_RETRY_BASE_DELAY: float = 1.0
    CONSUMER_RETRY_CAP_DELAY: float = 30.0
    # Outbox dispatcher: poll interval (s) between cycles when idle, max
    # dispatch attempts before a row is marked FAILED (terminal), bounded
    # linear backoff (min(attempts * base, cap)) on PublishError, and the
    # batch size claimed per cycle (SELECT ... FOR UPDATE SKIP LOCKED LIMIT).
    OUTBOX_POLL_INTERVAL: float = 1.0
    MAX_DISPATCH_ATTEMPTS: int = 10
    DISPATCH_BACKOFF_BASE: float = 1.0
    DISPATCH_BACKOFF_CAP: float = 60.0
    OUTBOX_CLAIM_BATCH_SIZE: int = 50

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

    # Embedding dimensions shared by the active provider and Milvus schema.
    EMBEDDING_MODEL: str = "BAAI/bge-large-zh-v1.5"
    EMBEDDING_DIMENSION: int = 1024
    # Remote BGE serving. When set, embeddings/reranking are served by an HTTP
    # model service (e.g. on a GPU/CPU server) instead of loading models in the
    # backend process. Empty => load locally via HuggingFaceEmbeddings.
    EMBEDDING_SERVICE_URL: str | None = None
    RERANK_SERVICE_URL: str | None = None
    # Comma-separated readiness components that must report ``ok`` before the
    # pod receives traffic. Model probes validate configuration/client wiring
    # without running paid inference; MinIO is actively probed.
    READINESS_REQUIRED_COMPONENTS: str = "mysql,redis,milvus,rabbitmq,minio,elasticsearch,llm,embedding,reranker"

    # Embedding/rerank provider selection. ``dashscope`` is the current default
    # and evaluation baseline (OpenAI-compatible embeddings + native rerank API).
    # ``bge`` remains selectable for a self-hosted remote service when the URLs
    # above are configured, or for local/offline loading when they are empty.
    EMBEDDING_PROVIDER: str = "dashscope"  # "dashscope" | "bge" | "local"
    RERANK_PROVIDER: str = "dashscope"  # "dashscope" | "bge" | "local"
    DASHSCOPE_API_KEY: str = ""
    # OpenAI-compatible embeddings endpoint.
    DASHSCOPE_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    DASHSCOPE_EMBEDDING_MODEL: str = "text-embedding-v4"
    # Must match EMBEDDING_DIMENSION + the Milvus collection dim (no schema change).
    DASHSCOPE_EMBEDDING_DIMENSIONS: int = 1024
    # Native rerank API base (OpenAI protocol has no rerank route).
    DASHSCOPE_RERANK_BASE_URL: str = "https://dashscope.aliyuncs.com"
    DASHSCOPE_RERANK_MODEL: str = "qwen3-rerank"

    # JWT
    JWT_SECRET_KEY: str = "change-me-in-production"

    # Multi-tenancy: a tenant_id scopes every resource lookup and is embedded in
    # cache keys so cross-tenant data can never be shared. Single-tenant
    # deployments use the default tenant.
    DEFAULT_TENANT_ID: str = "default"

    # LangSmith tracing (optional — LangChain auto-detects these env vars)
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "copilot"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Refresh-token cookie. The refresh token is issued in an HttpOnly cookie so
    # client-side JS cannot read it (defense against XSS token theft); the
    # access token stays in memory only and is short-lived. ``Secure`` must be
    # true in any non-localhost deployment - set it false for local HTTP dev or
    # the browser will not transmit the cookie over plain HTTP.
    COOKIE_SECURE: bool = True
    COOKIE_SAMESITE: str = "lax"  # "lax" | "strict" | "none"
    COOKIE_DOMAIN: str | None = None  # set to the site domain in production

    # Allowed CORS origins for the browser frontend (comma-separated). With
    # allow_credentials=True the browser rejects wildcard origins, so each
    # allowed origin must be explicit.
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"

    # Self-registration gate. When false (default) POST /auth/register returns
    # 403 - user provisioning is admin-only via the RBAC user-management API.
    # Enable only in trusted single-tenant deployments that want open signup.
    ALLOW_SELF_REGISTER: bool = False

    # --- RAG Degradation Settings ---
    RAG_DEGRADATION_ENABLED: bool = True
    RERANK_TIMEOUT_SECONDS: float = 5.0
    LLM_MAX_RETRIES: int = 2
    CONTEXT_TRIM_RATIO: float = 0.5
    FALLBACK_MODEL: str | None = None
    CONTEXT_MAX_TOKENS: int = 3000
    RETRIEVAL_TIMEOUT_SECONDS: float = 10.0
    # Document grading: confidence threshold below which retrieved docs are
    # deemed insufficient and the query falls through to rewrite/fallback.
    # mimo's judge is conservative; 0.5 lets grounded answers through while
    # still failing genuinely off-topic retrievals.
    GRADING_CONFIDENCE_THRESHOLD: float = 0.5
    # Basic/standard strategies can trust a strong cross-encoder signal and
    # skip the additional document-grading LLM call. Lower scores still go
    # through the judge, so out-of-scope questions fail safely.
    GRADING_FAST_PASS_SCORE: float = 0.3
    # Post-generation conflict detection: when enabled, answers citing >=2
    # distinct documents are checked (one extra judge call) for contradictory
    # values/terms on the same subject. On conflict a warning line is
    # prepended (the answer is never rewritten) and a knowledge gap is queued
    # for KNOWLEDGE_MANAGER adjudication. Off by default: pure incremental
    # feature, one flag to roll out or back instantly.
    ANSWER_CONFLICT_DETECTION_ENABLED: bool = False

    # RAG cache corpus version. Embedded in the RAG cache key
    # (rag:cache:{version}:{tenant}:{acl_fp}:{corpus_version}:{strategy}:{q})
    # so bumping this value invalidates every cache entry after the indexed
    # corpus changes (re-embed/re-index). Defaults to "1" so single-tenant
    # deployments need no configuration.
    RAG_CORPUS_VERSION: str = "1"


settings = Settings()
