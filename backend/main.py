"""FastAPI application entry point for GapFinder AI."""

from fastapi import FastAPI
from contextlib import asynccontextmanager
from backend.core.audit_context import install_audit_context
from backend.core.config import settings
from backend.core.errors import install_error_handling, install_request_context
from backend.core.logging import setup_logging, get_logger
from backend.core.metrics import install_metrics
from backend.core.openapi import OPENAPI_TAGS, build_description, install_openapi
from backend.core.rate_limit import install_rate_limiting
from backend.core.security_headers import install_security
from backend.database.base import DatabaseManager
from backend.api.routes import (
    assistant,
    attempts,
    auth,
    dashboard,
    gaps,
    health,
    materials,
    plans,
    quizzes,
    tasks,
    teacher,
    topics,
)
from backend.core.cache import close_cache
from backend.services.task_service import close_task_service
from backend.services.token_revocation import close_token_revocation_store


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    # Startup
    logger.info("Starting GapFinder AI application")
    setup_logging()
    await DatabaseManager.initialize()
    await DatabaseManager.create_all()
    
    yield
    
    # Shutdown
    logger.info("Shutting down GapFinder AI application")
    await close_token_revocation_store()
    await close_cache()
    await close_task_service()
    await DatabaseManager.dispose()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    
    app = FastAPI(
        title=settings.API_TITLE,
        version=settings.API_VERSION,
        description=build_description(settings),
        openapi_tags=OPENAPI_TAGS,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )
    # Adds error schemas, 401/429 responses and parameter docs to the schema.
    install_openapi(app, settings)

    # Exception handlers and the 500 error boundary (backend/core/errors.py).
    # First, so the boundary is innermost: CORS and security headers also
    # apply to its responses.
    install_error_handling(app)
    
    # Rate limiting. Installed before install_security so it sits inside CORS
    # and the security headers (429 responses carry them too).
    install_rate_limiting(app)

    # CORS, security headers and HTTPS redirect (settings-driven)
    install_security(app)

    # Client IP and user agent for audit entries (backend/services/audit_service.py)
    install_audit_context(app)

    # Request id (X-Request-ID header, error bodies, logs). Last = outermost,
    # so every response has it, rate limit rejections included.
    install_request_context(app)

    # Prometheus metrics: request count/duration middleware and GET /metrics
    # (backend/core/metrics.py). Outermost, so every response is counted.
    install_metrics(app)
    
    # Health check endpoints (liveness and readiness, unauthenticated)
    app.include_router(health.router)
    
    # API routes (remaining routers are added as they are implemented)
    app.include_router(auth.router, prefix="/api")
    app.include_router(materials.router, prefix="/api")
    app.include_router(topics.router, prefix="/api")
    app.include_router(quizzes.router, prefix="/api")
    app.include_router(attempts.router, prefix="/api")
    app.include_router(gaps.router, prefix="/api")
    app.include_router(plans.router, prefix="/api")
    app.include_router(assistant.router, prefix="/api")
    app.include_router(dashboard.router, prefix="/api")
    app.include_router(teacher.router, prefix="/api")
    app.include_router(tasks.router, prefix="/api")
    
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
    )
