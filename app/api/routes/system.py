"""System, health, model metadata, and metrics endpoints."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, Response, status

from app.api.schemas.underwriting import HealthResponse, ModelInfoResponse
from app.api.services.model_service import UnderwritingModelService

router = APIRouter(tags=["System & Metadata"])


def get_model_service(request: Request) -> UnderwritingModelService:
    """Dependency retrieving the application-scoped UnderwritingModelService."""
    service: UnderwritingModelService = request.app.state.service
    return service


ServiceDep = Annotated[UnderwritingModelService, Depends(get_model_service)]


@router.get("/health", response_model=HealthResponse, summary="Service & model health check")
def health_check(
    response: Response,
    service: ServiceDep,
) -> HealthResponse:
    """Return service health and model loading readiness."""
    health = service.get_health()
    if not health.model_loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return health


@router.get("/model-info", response_model=ModelInfoResponse, summary="Active model metadata")
def model_info(service: ServiceDep) -> ModelInfoResponse:
    """Return loaded model version, calibration method, thresholds, and feature schema."""
    return service.get_model_info()


@router.get("/metrics", summary="Evaluation, calibration, abstention, SHAP & fairness metrics")
def evaluation_metrics(service: ServiceDep) -> dict[str, Any]:
    """Return serialized validation and locked test evaluation summaries."""
    return service.get_metrics()
