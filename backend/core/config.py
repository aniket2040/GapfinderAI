"""Application configuration using pydantic BaseSettings."""

import re
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings
from typing import List, Literal, Optional

# A browser Origin value: http(s) scheme, host (or [IPv6]) and optional port.
CORS_ORIGIN_PATTERN = re.compile(r"^https?://(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(:\d{1,5})?$")


def split_csv(value: Optional[str]) -> List[str]:
    """Split a comma separated setting into stripped, non-empty items."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database Configuration
    DATABASE_URL: str = "postgresql+asyncpg://user:Aniket%402040@localhost:5432/gapfinder"
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 10
    DATABASE_POOL_TIMEOUT: int = 30  # seconds to wait for a pooled connection
    DATABASE_POOL_RECYCLE: int = 3600  # seconds before a connection is recycled
    
    # Redis Configuration
    REDIS_URL: str = "redis://localhost:6379/0"

    # Result cache (backend/core/cache.py). Optional: when Redis is down the
    # app runs without it. Empty CACHE_REDIS_URL falls back to REDIS_URL.
    CACHE_ENABLED: bool = True
    CACHE_REDIS_URL: Optional[str] = None
    CACHE_KEY_PREFIX: str = "gapfinder"
    CACHE_DEFAULT_TTL_SECONDS: int = Field(default=3600, ge=1)
    CACHE_TOPIC_HIERARCHY_TTL_SECONDS: int = Field(default=3600, ge=0)
    # Latest stored gap report per user (the report itself is also a database
    # row; see GapReportService). Kept short: it bounds how long a lookup that
    # raced with a new report can stay stale.
    CACHE_GAP_REPORT_TTL_SECONDS: int = Field(default=300, ge=0)
    CACHE_EMBEDDINGS_ENABLED: bool = True
    CACHE_EMBEDDING_TTL_SECONDS: int = Field(default=86400, ge=0)
    # Per Redis command; after a failure Redis is skipped for the retry period.
    CACHE_SOCKET_TIMEOUT_SECONDS: float = Field(default=0.5, gt=0)
    CACHE_RETRY_AFTER_SECONDS: float = Field(default=30.0, ge=0)

    # Readiness check (backend/api/routes/health.py, GET /health/ready).
    # Each dependency check gets this many seconds; the checks run concurrently.
    HEALTH_CHECK_TIMEOUT_SECONDS: float = Field(default=2.0, gt=0)
    # Redis is optional (the cache degrades gracefully): when it is down the
    # service is reported "degraded" but stays ready. Set true to fail
    # readiness instead (only when the cache is enabled).
    HEALTH_REDIS_REQUIRED: bool = False
    
    # Celery Configuration (async processing, see backend/workers/celery_app.py).
    # Empty or unset broker/result backend fall back to REDIS_URL.
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_RESULT_BACKEND: Optional[str] = None
    # Run tasks inline in the caller instead of sending them to a worker.
    CELERY_TASK_ALWAYS_EAGER: bool = False
    CELERY_RESULT_EXPIRES_SECONDS: int = Field(default=86400, ge=60)
    # Task is told to stop (SoftTimeLimitExceeded) at the soft limit and is
    # killed at the hard limit. The hard limit must exceed the soft limit.
    CELERY_TASK_SOFT_TIME_LIMIT_SECONDS: int = Field(default=600, ge=1)
    CELERY_TASK_TIME_LIMIT_SECONDS: int = Field(default=660, ge=1)
    # Retries for transient failures (exponential backoff with jitter).
    CELERY_TASK_MAX_RETRIES: int = Field(default=3, ge=0)
    CELERY_TASK_RETRY_BACKOFF_SECONDS: int = Field(default=5, ge=1)
    CELERY_TASK_RETRY_BACKOFF_MAX_SECONDS: int = Field(default=300, ge=1)
    CELERY_WORKER_CONCURRENCY: Optional[int] = Field(default=None, ge=1)
    CELERY_WORKER_PREFETCH_MULTIPLIER: int = Field(default=1, ge=1)
    # Keep retrying the broker connection when a worker starts before Redis.
    CELERY_BROKER_CONNECTION_RETRY: bool = True
    
    # JWT Configuration
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    
    # API Configuration
    API_TITLE: str = "GapFinder AI"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # File Upload Configuration
    MAX_UPLOAD_SIZE_MB: int = 50
    UPLOAD_DIRECTORY: str = "/tmp/uploads"
    ALLOWED_FILE_TYPES: list = ["pdf", "txt", "docx"]

    # File Storage Configuration
    STORAGE_BACKEND: str = "local"  # "local", "s3", or "minio"
    S3_ENDPOINT_URL: Optional[str] = None  # e.g. http://localhost:9000 for MinIO
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None
    S3_BUCKET_NAME: str = "gapfinder-uploads"
    S3_REGION: str = "us-east-1"
    
    # LLM Configuration
    LLM_PROVIDER: str = "gemini"  # "gemini" or "openai"
    GEMINI_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    LLM_MODEL: str = "gemini-3.5-flash"
    LLM_TEMPERATURE: float = 0.7
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIMENSION: int = 768  # gemini-embedding-001 supports 768, 1536, or 3072
    # "gemini", "openai" or "local" (sentence-transformers); empty = LLM_PROVIDER
    EMBEDDING_PROVIDER: Optional[str] = None
    EMBEDDING_BATCH_SIZE: int = Field(default=100, ge=1)  # texts per API call
    EMBEDDING_MAX_RETRIES: int = Field(default=3, ge=0)
    EMBEDDING_TIMEOUT_SECONDS: float = 30.0
    
    # Resilience (backend/core/resilience.py). Retries apply to transient
    # failures only (timeouts, connection errors, HTTP 408/429/5xx), with
    # exponential backoff: delay = min(MAX_DELAY, BASE_DELAY * 2^attempt),
    # reduced by up to JITTER (fraction) at random.
    RETRY_MAX_ATTEMPTS: int = Field(default=3, ge=1)
    RETRY_BASE_DELAY_SECONDS: float = Field(default=0.5, ge=0)
    RETRY_MAX_DELAY_SECONDS: float = Field(default=10.0, ge=0)
    RETRY_JITTER: float = Field(default=0.5, ge=0, le=1)
    # Attempts per chat model call (the provider clients retry on their own too).
    LLM_RETRY_MAX_ATTEMPTS: int = Field(default=2, ge=1)
    # Circuit breaker per external service: after FAILURE_THRESHOLD consecutive
    # transient failures calls fail fast for RECOVERY_SECONDS, then up to
    # HALF_OPEN_MAX_CALLS trial calls run; SUCCESS_THRESHOLD successes close it.
    CIRCUIT_BREAKER_ENABLED: bool = True
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = Field(default=5, ge=1)
    CIRCUIT_BREAKER_RECOVERY_SECONDS: float = Field(default=30.0, gt=0)
    CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS: int = Field(default=1, ge=1)
    CIRCUIT_BREAKER_SUCCESS_THRESHOLD: int = Field(default=1, ge=1)

    # Text Chunking Configuration (RAG). Sizes are in tokens.
    CHUNK_SIZE: int = Field(default=800, ge=500, le=1000)
    CHUNK_OVERLAP: int = Field(default=150, ge=100, le=200)
    CHUNK_TOKEN_ENCODING: str = "cl100k_base"  # tiktoken encoding name

    # Re-ranking and context selection (RAG retrieval steps 5-6)
    RERANKER_ENABLED: bool = True
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_BATCH_SIZE: int = Field(default=32, ge=1)
    RERANKER_MAX_LENGTH: int = Field(default=512, ge=1)  # tokens per pair
    # Fused candidates re-ranked per requested chunk (top_k * this).
    RERANK_CANDIDATE_MULTIPLIER: int = Field(default=4, ge=1)
    # Token budget for retrieved chunks passed to the LLM.
    RAG_MAX_CONTEXT_TOKENS: int = Field(default=4000, ge=1)

    # Quiz attempts: an in-progress attempt older than this is abandoned.
    # A quiz's configuration["time_limit_minutes"] takes precedence; 0 = no limit.
    ATTEMPT_TIMEOUT_MINUTES: int = Field(default=120, ge=0)

    # Answer evaluation after submission: "inline" evaluates in the request
    # (backend.ai.answer_evaluator_service.InlineEvaluationTrigger),
    # "pending" only stores the answer (evaluation_status stays "pending").
    EVALUATION_MODE: Literal["inline", "pending"] = "inline"
    # Attempts per answer for inline evaluation (retries transient failures)
    EVALUATION_INLINE_MAX_ATTEMPTS: int = Field(default=2, ge=1, le=5)

    # Gap analysis: the latest stored (unfiltered) gap report is reused for
    # this many seconds unless newer answers were evaluated; 0 = always recompute.
    GAP_REPORT_TTL_SECONDS: int = Field(default=3600, ge=0)

    # Audit trail (backend/services/audit_service.py): AI decisions, user
    # actions and resource access are written to the ``audit_logs`` table.
    # Audit writes use their own session and never fail the audited operation.
    AUDIT_LOGGING_ENABLED: bool = True

    # Vector Database Configuration
    VECTOR_DB_TYPE: str = "pgvector"  # or "pinecone", "weaviate"
    # pgvector HNSW index (Requirement 10.8). M and EF_CONSTRUCTION are build
    # parameters: they apply when the index is (re)built by an Alembic
    # migration (0006), not to an existing index. EF_SEARCH is the candidate
    # list size per query (hnsw.ef_search); it can be changed without a rebuild.
    VECTOR_HNSW_M: int = Field(default=16, ge=2, le=100)
    VECTOR_HNSW_EF_CONSTRUCTION: int = Field(default=64, ge=4, le=1000)
    VECTOR_HNSW_EF_SEARCH: int = Field(default=100, ge=1, le=1000)
    # Embeddings written per INSERT statement (4 bind parameters per row).
    VECTOR_UPSERT_BATCH_SIZE: int = Field(default=500, ge=1, le=5000)

    # CORS (backend/core/security_headers.py). List values are comma separated.
    # Origins are exact matches of the browser's Origin header: scheme, host and
    # optional port, no path and no trailing slash (e.g. https://app.example.com).
    # The defaults are local development origins; set explicit origins in production.
    # A wildcard origin ("*") is rejected while CORS_ALLOW_CREDENTIALS is true.
    CORS_ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:8000"
    CORS_ALLOWED_METHODS: str = "GET,POST,PUT,PATCH,DELETE,OPTIONS"
    CORS_ALLOWED_HEADERS: str = "Authorization,Content-Type,Accept,X-Requested-With"
    # Response headers that browser JavaScript may read on cross-origin requests
    # (the rate limit headers and Retry-After are not readable otherwise).
    CORS_EXPOSE_HEADERS: str = (
        "X-RateLimit-Limit,X-RateLimit-Remaining,X-RateLimit-Reset,Retry-After,X-Request-ID"
    )
    # Lets browsers send cookies and HTTP auth with cross-origin requests
    # (fetch credentials: "include"). The API itself authenticates with bearer tokens.
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_MAX_AGE_SECONDS: int = Field(default=600, ge=0)

    # Security response headers. An empty value omits that header.
    SECURITY_HEADERS_ENABLED: bool = True
    # Policy for API responses (JSON only, nothing to load).
    SECURITY_CSP: str = (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )
    # Relaxed policy used only for /docs, /redoc and the OpenAPI schema, which
    # load Swagger UI / ReDoc assets from CDNs and use inline scripts.
    SECURITY_CSP_DOCS: str = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.redoc.ly; "
        "worker-src 'self' blob:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )
    SECURITY_X_FRAME_OPTIONS: str = "DENY"
    SECURITY_X_CONTENT_TYPE_OPTIONS: str = "nosniff"
    SECURITY_REFERRER_POLICY: str = "strict-origin-when-cross-origin"
    SECURITY_PERMISSIONS_POLICY: str = (
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    )
    # Strict-Transport-Security is only sent on HTTPS requests.
    HSTS_MAX_AGE_SECONDS: int = Field(default=31536000, ge=0)
    HSTS_INCLUDE_SUBDOMAINS: bool = True
    HSTS_PRELOAD: bool = False

    # HTTPS enforcement: redirect plain HTTP requests to HTTPS (off by default).
    HTTPS_REDIRECT_ENABLED: bool = False
    HTTPS_REDIRECT_STATUS_CODE: int = 307  # 301, 302, 307 or 308
    # Treat X-Forwarded-Proto as the request scheme (reverse proxy / load balancer).
    HTTPS_TRUST_FORWARDED_PROTO: bool = True
    # Comma separated paths served over HTTP without redirect (health probes).
    HTTPS_REDIRECT_EXEMPT_PATHS: str = "/health,/health/ready"

    # Rate limiting (backend/core/rate_limit.py). Limits use the ``limits``
    # syntax, e.g. "5/minute" or "10/minute;100/hour" (all must hold). An
    # empty endpoint limit falls back to RATE_LIMIT_DEFAULT; an empty
    # RATE_LIMIT_DEFAULT leaves unlisted endpoints unlimited.
    RATE_LIMIT_ENABLED: bool = True
    # "memory://" is per process; use a Redis URL (e.g. REDIS_URL) with several workers.
    RATE_LIMIT_STORAGE_URI: str = "memory://"
    RATE_LIMIT_STRATEGY: Literal[
        "fixed-window", "moving-window", "fixed-window-elastic-expiry"
    ] = "fixed-window"
    RATE_LIMIT_HEADERS_ENABLED: bool = True
    # Use the first X-Forwarded-For address as client IP (only behind a trusted proxy).
    RATE_LIMIT_TRUST_FORWARDED_FOR: bool = False
    # Comma separated paths that are never limited.
    RATE_LIMIT_EXEMPT_PATHS: str = "/health,/health/ready"
    # Per client (user id when authenticated, else IP) and endpoint.
    RATE_LIMIT_DEFAULT: str = "120/minute"
    RATE_LIMIT_LOGIN: str = "5/minute"
    RATE_LIMIT_REGISTER: str = "3/minute"
    RATE_LIMIT_REFRESH: str = "10/minute"
    RATE_LIMIT_QUIZ_GENERATE: str = "10/minute"
    RATE_LIMIT_ASSISTANT_MESSAGE: str = "20/minute"
    RATE_LIMIT_UPLOAD: str = "5/minute"
    RATE_LIMIT_PLAN_GENERATE: str = "10/minute"
    RATE_LIMIT_ANSWER_SUBMIT: str = "60/minute"
    RATE_LIMIT_GAP_ANALYSIS: str = "20/minute"

    # Prometheus metrics (backend/core/metrics.py). ``GET METRICS_PATH`` serves
    # the text exposition format; it is exempt from rate limiting and the HTTPS
    # redirect. The output holds counts and timings only (route templates, no ids).
    METRICS_ENABLED: bool = True
    METRICS_PATH: str = "/metrics"
    # Optional bearer token required by the endpoint (empty = no token).
    METRICS_AUTH_TOKEN: str = ""
    # Comma separated client networks (CIDR) allowed to scrape; empty = any
    # client. The default allows loopback and private networks (a scraper in the
    # same host, VPC or Docker network). Combined with METRICS_AUTH_TOKEN, both
    # checks must pass. Behind a reverse proxy every request seems to come from
    # the proxy's (private) address: set METRICS_AUTH_TOKEN or block the path at
    # the proxy.
    METRICS_ALLOWED_NETWORKS: str = (
        "127.0.0.0/8,::1/128,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
    )

    @model_validator(mode="after")
    def _validate_security_settings(self) -> "Settings":
        if self.CORS_ALLOW_CREDENTIALS and "*" in split_csv(self.CORS_ALLOWED_ORIGINS):
            raise ValueError(
                "CORS_ALLOWED_ORIGINS must list explicit origins, not '*', "
                "while CORS_ALLOW_CREDENTIALS is true"
            )
        for origin in split_csv(self.CORS_ALLOWED_ORIGINS):
            if origin != "*" and not CORS_ORIGIN_PATTERN.match(origin):
                raise ValueError(
                    f"CORS_ALLOWED_ORIGINS entry {origin!r} must look like "
                    "scheme://host[:port] (http or https, no path, no trailing slash)"
                )
        if self.HTTPS_REDIRECT_STATUS_CODE not in (301, 302, 307, 308):
            raise ValueError("HTTPS_REDIRECT_STATUS_CODE must be 301, 302, 307 or 308")
        # pgvector rejects an HNSW index with ef_construction < 2 * m.
        if self.VECTOR_HNSW_EF_CONSTRUCTION < 2 * self.VECTOR_HNSW_M:
            raise ValueError(
                "VECTOR_HNSW_EF_CONSTRUCTION must be at least 2 * VECTOR_HNSW_M"
            )
        return self

    @property
    def cors_origins(self) -> List[str]:
        return split_csv(self.CORS_ALLOWED_ORIGINS)

    @property
    def cors_methods(self) -> List[str]:
        return split_csv(self.CORS_ALLOWED_METHODS)

    @property
    def cors_headers(self) -> List[str]:
        return split_csv(self.CORS_ALLOWED_HEADERS)

    @property
    def cors_expose_headers(self) -> List[str]:
        return split_csv(self.CORS_EXPOSE_HEADERS)

    @property
    def https_redirect_exempt_paths(self) -> List[str]:
        paths = split_csv(self.HTTPS_REDIRECT_EXEMPT_PATHS)
        if self.METRICS_ENABLED and self.METRICS_PATH not in paths:
            paths.append(self.METRICS_PATH)
        return paths

    @property
    def rate_limit_exempt_paths(self) -> List[str]:
        paths = split_csv(self.RATE_LIMIT_EXEMPT_PATHS)
        if self.METRICS_ENABLED and self.METRICS_PATH not in paths:
            paths.append(self.METRICS_PATH)
        return paths

    @property
    def metrics_allowed_networks(self) -> List[str]:
        return split_csv(self.METRICS_ALLOWED_NETWORKS)

    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"


settings = Settings()
