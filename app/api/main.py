"""FastAPI application factory, lifespan artifact loading, and privacy-safe logging."""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes.inference import router as inference_router
from app.api.routes.system import router as system_router
from app.api.services.model_service import UnderwritingModelService
from underwriting.utils.exceptions import (
    DataValidationError,
    DecisionPolicyError,
    ModelNotLoadedError,
)
from underwriting.utils.logging import get_logger

logger = get_logger("app.api")


def create_app(
    service: UnderwritingModelService | None = None,
    load_on_startup: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application with Swagger documentation."""
    resolved_service = service or UnderwritingModelService()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.service = resolved_service
        if load_on_startup and not resolved_service.is_loaded:
            try:
                resolved_service.load_artifacts()
            except Exception as exc:  # pragma: no cover - defensive startup guard
                logger.error("Failed to load model artifacts on startup: %s", exc)
        yield

    application = FastAPI(
        title="Underwriting Decision Safety Platform API",
        version=resolved_service.app_cfg.project.version,
        description=(
            "Educational decision-support API providing calibrated credit-risk probabilities, "
            "uncertainty-aware human-review routing, local SHAP explanations, and "
            "cost-sensitive policy simulation. Does NOT make real lending decisions."
        ),
        lifespan=lifespan,
    )
    application.state.service = resolved_service

    @application.middleware("http")
    async def structured_request_logging(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        # Never log request bodies or sensitive applicant features
        logger.info(
            "request_id=%s method=%s path=%s status=%d latency_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    @application.exception_handler(ModelNotLoadedError)
    async def handle_model_not_loaded(
        request: Request,
        exc: ModelNotLoadedError,
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @application.exception_handler(DecisionPolicyError)
    @application.exception_handler(DataValidationError)
    async def handle_bad_policy_or_data(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    application.include_router(system_router)
    application.include_router(inference_router)

    frontend_dir = resolved_service.root_dir / "app" / "frontend"
    if frontend_dir.is_dir():
        application.mount(
            "/static", StaticFiles(directory=str(frontend_dir)), name="frontend-static"
        )

        @application.get("/", include_in_schema=False)
        def serve_frontend() -> FileResponse:
            """Serve the HTML/CSS/JS Underwriting Decision Safety web UI."""
            return FileResponse(str(frontend_dir / "index.html"))

    figures_dir = resolved_service.root_dir / "reports" / "figures"
    if figures_dir.is_dir():
        application.mount(
            "/figures", StaticFiles(directory=str(figures_dir)), name="report-figures"
        )

    return application


app = create_app()
