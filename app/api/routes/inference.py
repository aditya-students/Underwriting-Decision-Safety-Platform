"""Inference, SHAP explanation, and decision-policy simulation endpoints."""

from fastapi import APIRouter

from app.api.routes.system import ServiceDep
from app.api.schemas.underwriting import (
    BatchPredictRequest,
    BatchPredictResponse,
    ExplainRequest,
    ExplainResponse,
    PolicyEvaluateRequest,
    PolicyEvaluateResponse,
    PredictionResult,
    PredictRequest,
)

router = APIRouter(tags=["Inference & Decision Safety"])


@router.post(
    "/predict",
    response_model=PredictionResult,
    summary="Single-applicant calibrated risk & abstention recommendation",
)
def predict(
    payload: PredictRequest,
    service: ServiceDep,
) -> PredictionResult:
    """Predict calibrated credit-risk probability and route to Approve/Reject/Human Review."""
    return service.predict_single(
        applicant=payload.applicant,
        policy_override=payload.policy,
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    summary="Batch calibrated predictions with abstention summary",
)
def predict_batch(
    payload: BatchPredictRequest,
    service: ServiceDep,
) -> BatchPredictResponse:
    """Predict calibrated probabilities and routing summary for up to 500 applicants."""
    return service.predict_batch(payload)


@router.post(
    "/explain",
    response_model=ExplainResponse,
    summary="Local SHAP explanation for a single applicant",
)
def explain(
    payload: ExplainRequest,
    service: ServiceDep,
) -> ExplainResponse:
    """Return top positive/negative SHAP feature contributions and routing outcome."""
    return service.explain_applicant(payload)


@router.post(
    "/decision-policy/evaluate",
    response_model=PolicyEvaluateResponse,
    summary="Simulate abstention thresholds and hypothetical costs",
)
def evaluate_decision_policy(
    payload: PolicyEvaluateRequest,
    service: ServiceDep,
) -> PolicyEvaluateResponse:
    """Evaluate custom abstention thresholds and hypothetical decision costs on split data."""
    return service.evaluate_decision_policy(payload)
