"""Pydantic request and response schemas for the Underwriting Decision Safety API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from underwriting.data.schema import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from underwriting.decision.abstention import DecisionOutcome


class PolicyOverride(BaseModel):
    """Optional abstention policy override for inference endpoints."""

    policy_name: (
        Literal[
            "recommended_cost_optimal",
            "conservative",
            "balanced",
            "quality_first",
            "high_coverage",
        ]
        | None
    ) = Field(
        default=None,
        description="Optional preset policy name; ignored if explicit thresholds are supplied.",
    )
    approve_threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Minimum P(good) required for APPROVE_RECOMMENDATION.",
    )
    reject_threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Maximum P(good) allowed for REJECT_RECOMMENDATION.",
    )

    @model_validator(mode="after")
    def validate_threshold_pair(self) -> "PolicyOverride":
        """Require both thresholds if one is given, and reject < approve."""
        if (self.approve_threshold is None) != (self.reject_threshold is None):
            raise ValueError(
                "Both approve_threshold and reject_threshold must be provided together."
            )
        if (
            self.approve_threshold is not None
            and self.reject_threshold is not None
            and self.reject_threshold >= self.approve_threshold
        ):
            raise ValueError("reject_threshold must be strictly less than approve_threshold.")
        return self


class ApplicantFeatures(BaseModel):
    """Validated 20 original German Credit attributes for simulated decision support."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "checking_account_status": "A12",
                "duration_months": 24,
                "credit_history": "A32",
                "purpose": "A43",
                "credit_amount": 2500,
                "savings_account": "A61",
                "employment_duration": "A73",
                "installment_rate_pct": 3,
                "personal_status_sex": "A93",
                "other_debtors_guarantors": "A101",
                "present_residence_since": 2,
                "property": "A121",
                "age_years": 34,
                "other_installment_plans": "A143",
                "housing": "A152",
                "existing_credits_count": 1,
                "job": "A173",
                "dependents_count": 1,
                "telephone": "A192",
                "foreign_worker": "A201",
            }
        },
    )

    checking_account_status: str
    duration_months: int = Field(
        ge=int(NUMERICAL_FEATURES["duration_months"].min_value),
        le=int(NUMERICAL_FEATURES["duration_months"].max_value),
    )
    credit_history: str
    purpose: str
    credit_amount: float = Field(
        ge=NUMERICAL_FEATURES["credit_amount"].min_value,
        le=NUMERICAL_FEATURES["credit_amount"].max_value,
    )
    savings_account: str
    employment_duration: str
    installment_rate_pct: int = Field(
        ge=int(NUMERICAL_FEATURES["installment_rate_pct"].min_value),
        le=int(NUMERICAL_FEATURES["installment_rate_pct"].max_value),
    )
    personal_status_sex: str
    other_debtors_guarantors: str
    present_residence_since: int = Field(
        ge=int(NUMERICAL_FEATURES["present_residence_since"].min_value),
        le=int(NUMERICAL_FEATURES["present_residence_since"].max_value),
    )
    property: str
    age_years: int = Field(
        ge=int(NUMERICAL_FEATURES["age_years"].min_value),
        le=int(NUMERICAL_FEATURES["age_years"].max_value),
    )
    other_installment_plans: str
    housing: str
    existing_credits_count: int = Field(
        ge=int(NUMERICAL_FEATURES["existing_credits_count"].min_value),
        le=int(NUMERICAL_FEATURES["existing_credits_count"].max_value),
    )
    job: str
    dependents_count: int = Field(
        ge=int(NUMERICAL_FEATURES["dependents_count"].min_value),
        le=int(NUMERICAL_FEATURES["dependents_count"].max_value),
    )
    telephone: str
    foreign_worker: str

    @field_validator(
        "checking_account_status",
        "credit_history",
        "purpose",
        "savings_account",
        "employment_duration",
        "personal_status_sex",
        "other_debtors_guarantors",
        "property",
        "other_installment_plans",
        "housing",
        "job",
        "telephone",
        "foreign_worker",
    )
    @classmethod
    def validate_categorical_code(cls, value: str, info: Any) -> str:
        """Validate categorical feature against documented UCI German Credit codes."""
        field_name = str(info.field_name)
        allowed = CATEGORICAL_FEATURES[field_name].allowed_codes
        cleaned = value.strip()
        if cleaned not in allowed:
            raise ValueError(
                f"Invalid code '{cleaned}' for '{field_name}'. Allowed: {sorted(allowed.keys())}"
            )
        return cleaned


class PredictRequest(BaseModel):
    """Single-applicant prediction request with optional policy override."""

    applicant: ApplicantFeatures
    policy: PolicyOverride | None = None


class BatchPredictRequest(BaseModel):
    """Batch prediction request supporting up to 500 applicants per call."""

    applicants: list[ApplicantFeatures] = Field(min_length=1, max_length=500)
    policy: PolicyOverride | None = None


class ExplainRequest(BaseModel):
    """Local SHAP explanation request for a single applicant."""

    applicant: ApplicantFeatures
    top_k: int = Field(default=10, ge=1, le=30)
    policy: PolicyOverride | None = None


class ThresholdsUsed(BaseModel):
    """Active decision thresholds applied to a prediction."""

    policy_name: str
    reject_threshold: float
    approve_threshold: float


class PredictionResult(BaseModel):
    """Calibrated probability, uncertainty diagnostics, and decision recommendation."""

    prob_good: float
    prob_bad: float
    confidence: float
    predictive_entropy_bits: float
    decision_boundary_margin: float
    decision: DecisionOutcome
    human_review_required: bool
    thresholds_used: ThresholdsUsed
    model_name: str
    model_version: str
    calibration_method: str
    disclaimer: str


class BatchPredictionSummary(BaseModel):
    """Aggregate routing counts for a batch prediction call."""

    total: int
    approve_count: int
    reject_count: int
    human_review_count: int
    human_review_rate: float


class BatchPredictResponse(BaseModel):
    """Batch inference response containing item predictions and routing summary."""

    predictions: list[PredictionResult]
    summary: BatchPredictionSummary
    model_name: str
    model_version: str
    disclaimer: str


class ShapContributionItem(BaseModel):
    """Single feature attribution item for local SHAP explanation."""

    feature: str
    transformed_value: float
    shap_value: float
    abs_shap_value: float


class ExplainResponse(BaseModel):
    """Local SHAP explanation alongside decision routing and disclaimer."""

    predicted_prob_good: float
    decision: DecisionOutcome
    human_review_required: bool
    base_value: float
    explainer_type: str
    top_positive_contributors: list[ShapContributionItem]
    top_negative_contributors: list[ShapContributionItem]
    top_contributions: list[ShapContributionItem]
    model_name: str
    model_version: str
    disclaimer: str


class PolicyEvaluateRequest(BaseModel):
    """Custom abstention threshold and hypothetical cost-simulation request."""

    approve_threshold: float = Field(default=0.80, gt=0.0, lt=1.0)
    reject_threshold: float = Field(default=0.45, gt=0.0, lt=1.0)
    false_positive_cost: float = Field(default=5.0, ge=0.0)
    false_negative_cost: float = Field(default=1.0, ge=0.0)
    human_review_cost: float = Field(default=0.5, ge=0.0)
    automated_decision_cost: float = Field(default=0.05, ge=0.0)
    max_review_rate: float = Field(default=0.40, gt=0.0, le=1.0)
    split: Literal["validation", "test"] = "validation"

    @model_validator(mode="after")
    def validate_threshold_ordering(self) -> "PolicyEvaluateRequest":
        """Ensure reject_threshold < approve_threshold."""
        if self.reject_threshold >= self.approve_threshold:
            raise ValueError("reject_threshold must be strictly less than approve_threshold.")
        return self


class PolicyEvaluateResponse(BaseModel):
    """Simulated policy evaluation metrics on validation or held-out test split."""

    split: str
    policy_name: str
    approve_threshold: float
    reject_threshold: float
    total_count: int
    approve_count: int
    reject_count: int
    auto_decision_count: int
    human_review_count: int
    overall_coverage: float
    human_review_rate: float
    auto_decision_accuracy: float | None
    auto_decision_precision: float | None
    auto_decision_recall: float | None
    auto_decision_f1: float | None
    error_rate: float | None
    false_approval_rate: float | None
    false_rejection_rate: float | None
    expected_decision_cost: float
    total_expected_cost: float
    meets_capacity_constraint: bool
    model_version: str
    disclaimer: str


class HealthResponse(BaseModel):
    """API health check payload."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str
    calibration_method: str | None = None


class ModelInfoResponse(BaseModel):
    """Model identity, configuration, and feature schema metadata."""

    project_name: str
    model_version: str
    model_name: str
    calibration_method: str
    random_seed: int
    hyperparameters: dict[str, Any]
    default_thresholds: ThresholdsUsed
    available_policies: dict[str, dict[str, float]]
    raw_features: list[str]
    disclaimer: str
