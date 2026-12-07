"""Inference, explanation, and policy-simulation service for the FastAPI backend."""

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.api.schemas.underwriting import (
    ApplicantFeatures,
    BatchPredictionSummary,
    BatchPredictRequest,
    BatchPredictResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PolicyEvaluateRequest,
    PolicyEvaluateResponse,
    PolicyOverride,
    PredictionResult,
    ShapContributionItem,
    ThresholdsUsed,
)
from underwriting.data.schema import FEATURE_COLUMN_ORDER
from underwriting.decision.abstention import (
    AbstentionPolicy,
    DecisionOutcome,
    compute_prediction_uncertainty,
)
from underwriting.decision.cost_policy import COST_DISCLAIMER, CostAssumptions, evaluate_policy_cost
from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.explainability.shap_explainer import SHAP_DISCLAIMER, explain_single_instance
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import (
    AppConfig,
    PolicyConfig,
    get_project_root,
    load_app_config,
    load_policy_config,
)
from underwriting.utils.exceptions import ModelNotLoadedError
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

SIMULATED_DISCLAIMER = (
    "Simulated educational decision-support output only. Does NOT make real lending decisions."
)


class UnderwritingModelService:
    """Loads frozen model, policy, and evaluation artifacts once at startup."""

    def __init__(
        self,
        root_dir: Path | None = None,
        app_cfg: AppConfig | None = None,
        policy_cfg: PolicyConfig | None = None,
    ) -> None:
        self.root_dir = root_dir or get_project_root()
        self.app_cfg = app_cfg or load_app_config(self.root_dir / "configs" / "config.yaml")
        self.policy_cfg = policy_cfg or load_policy_config(
            self.root_dir / "configs" / "policy_config.yaml"
        )

        self.model: Any = None
        self.model_name: str = "unknown"
        self.calibration_method: str = "unknown"
        self.hyperparameters: dict[str, Any] = {}
        self.default_policy: AbstentionPolicy = AbstentionPolicy(
            name="balanced",
            approve_threshold=self.policy_cfg.abstention.default_approve_threshold,
            reject_threshold=self.policy_cfg.abstention.default_reject_threshold,
        )
        self.x_background: pd.DataFrame | None = None
        self.split_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.metrics_cache: dict[str, Any] = {}
        self._is_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        """Whether the calibrated model artifact has been loaded."""
        return self._is_loaded and self.model is not None

    def load_artifacts(self) -> None:
        """Load calibrated model, metadata, SHAP background, and cached split probabilities."""
        models_dir = self.root_dir / self.app_cfg.paths.artifacts_dir / "models"
        cal_meta_path = models_dir / "calibration_metadata.json"
        cal_model_path = models_dir / "calibrated_model.joblib"

        if not cal_model_path.is_file():
            raise ModelNotLoadedError(f"Calibrated model artifact not found: {cal_model_path}")

        self.model = joblib.load(cal_model_path)

        if cal_meta_path.is_file():
            cal_meta = json.loads(cal_meta_path.read_text(encoding="utf-8"))
            self.model_name = str(cal_meta.get("base_model_name", "calibrated_classifier"))
            self.calibration_method = str(cal_meta.get("selected_calibration_method", "unknown"))

        selected_path = models_dir / "selected_model.json"
        if selected_path.is_file():
            selected_meta = json.loads(selected_path.read_text(encoding="utf-8"))
            self.hyperparameters = dict(selected_meta.get("best_params", {}))

        rec_policy_path = models_dir / "recommended_policy.json"
        if rec_policy_path.is_file():
            rec_meta = json.loads(rec_policy_path.read_text(encoding="utf-8"))["recommended_policy"]
            self.default_policy = AbstentionPolicy(
                name=str(rec_meta["name"]),
                approve_threshold=float(rec_meta["approve_threshold"]),
                reject_threshold=float(rec_meta["reject_threshold"]),
            )

        splits_dir = self.root_dir / self.app_cfg.paths.processed_dir / "splits"
        if (splits_dir / "train.parquet").is_file():
            splits = load_splits(splits_dir)
            x_train, _, x_val, y_val, x_test, y_test = extract_split_xy(splits)
            self.x_background = x_train.iloc[:100].copy()
            self.split_cache["validation"] = (
                np.asarray(y_val, dtype=int),
                predict_positive_probability(self.model, x_val),
            )
            self.split_cache["test"] = (
                np.asarray(y_test, dtype=int),
                predict_positive_probability(self.model, x_test),
            )

        self.metrics_cache = self._load_report_metrics()
        self._is_loaded = True
        logger.info(
            "Model service loaded | model=%s | calibration=%s | version=%s",
            self.model_name,
            self.calibration_method,
            self.app_cfg.project.version,
        )

    @staticmethod
    def _sanitize_json_value(value: Any) -> Any:
        """Convert non-finite floats (NaN/Inf) to None for strict browser JSON parsing."""
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {k: UnderwritingModelService._sanitize_json_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [UnderwritingModelService._sanitize_json_value(item) for item in value]
        return value

    def _load_report_metrics(self) -> dict[str, Any]:
        """Load JSON evaluation artifacts from reports/ without exposing raw rows."""
        reports_dir = self.root_dir / self.app_cfg.paths.reports_dir
        report_files = {
            "data_quality": "data_quality_report.json",
            "eda_summary": "eda_summary.json",
            "model_comparison_baseline": "model_comparison_baseline.json",
            "model_comparison_tuned": "model_comparison_tuned.json",
            "calibration": "calibration_report.json",
            "abstention": "abstention_policy_report.json",
            "cost_optimization": "cost_optimization_report.json",
            "shap": "shap_report.json",
            "fairness": "fairness_report.json",
            "final_test_evaluation": "final_test_evaluation.json",
            "model_card": "model_card.json",
            "drift": "monitoring/drift_report.json",
        }
        loaded: dict[str, Any] = {}
        for key, filename in report_files.items():
            path = reports_dir / filename
            if path.is_file():
                raw = json.loads(path.read_text(encoding="utf-8"))
                loaded[key] = self._sanitize_json_value(raw)
        return loaded

    def _ensure_loaded(self) -> None:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model artifacts are not loaded.")

    def _resolve_policy(self, override: PolicyOverride | None) -> AbstentionPolicy:
        """Resolve effective abstention policy from override or startup defaults."""
        if override is None:
            return self.default_policy
        if override.approve_threshold is not None and override.reject_threshold is not None:
            return AbstentionPolicy(
                name="custom_override",
                approve_threshold=override.approve_threshold,
                reject_threshold=override.reject_threshold,
            )
        if override.policy_name is not None:
            if override.policy_name == self.default_policy.name:
                return self.default_policy
            preset = self.policy_cfg.abstention.policies.get(override.policy_name)
            if preset is not None:
                return AbstentionPolicy(
                    name=override.policy_name,
                    approve_threshold=preset.approve_threshold,
                    reject_threshold=preset.reject_threshold,
                )
        return self.default_policy

    @staticmethod
    def _applicants_to_dataframe(applicants: list[ApplicantFeatures]) -> pd.DataFrame:
        """Convert validated Pydantic applicants into ordered DataFrame."""
        rows = [item.model_dump() for item in applicants]
        return pd.DataFrame(rows, columns=list(FEATURE_COLUMN_ORDER))

    def get_health(self) -> HealthResponse:
        """Return API readiness and model loading status."""
        return HealthResponse(
            status="healthy" if self.is_loaded else "degraded",
            model_loaded=self.is_loaded,
            model_name=self.model_name if self.is_loaded else None,
            model_version=self.app_cfg.project.version,
            calibration_method=self.calibration_method if self.is_loaded else None,
        )

    def get_model_info(self) -> ModelInfoResponse:
        """Return model metadata, thresholds, and schema summary."""
        self._ensure_loaded()
        available_policies: dict[str, dict[str, float]] = {
            self.default_policy.name: {
                "reject_threshold": self.default_policy.reject_threshold,
                "approve_threshold": self.default_policy.approve_threshold,
            }
        }
        for name, pair in self.policy_cfg.abstention.policies.items():
            available_policies[name] = {
                "reject_threshold": pair.reject_threshold,
                "approve_threshold": pair.approve_threshold,
            }

        return ModelInfoResponse(
            project_name=self.app_cfg.project.name,
            model_version=self.app_cfg.project.version,
            model_name=self.model_name,
            calibration_method=self.calibration_method,
            random_seed=self.app_cfg.project.random_seed,
            hyperparameters=self.hyperparameters,
            default_thresholds=ThresholdsUsed(
                policy_name=self.default_policy.name,
                reject_threshold=self.default_policy.reject_threshold,
                approve_threshold=self.default_policy.approve_threshold,
            ),
            available_policies=available_policies,
            raw_features=list(FEATURE_COLUMN_ORDER),
            disclaimer=SIMULATED_DISCLAIMER,
        )

    def get_metrics(self) -> dict[str, Any]:
        """Return evaluation, calibration, abstention, cost, SHAP, and fairness metrics."""
        self._ensure_loaded()
        return {
            "model_version": self.app_cfg.project.version,
            "model_name": self.model_name,
            "calibration_method": self.calibration_method,
            "reports": self.metrics_cache,
        }

    def predict_single(
        self,
        applicant: ApplicantFeatures,
        policy_override: PolicyOverride | None = None,
    ) -> PredictionResult:
        """Predict calibrated credit-risk probability and abstention recommendation."""
        self._ensure_loaded()
        policy = self._resolve_policy(policy_override)
        df = self._applicants_to_dataframe([applicant])
        probs = predict_positive_probability(self.model, df)
        unc_row = compute_prediction_uncertainty(probs, policy).iloc[0]
        decision = DecisionOutcome(str(unc_row["decision"]))

        return PredictionResult(
            prob_good=float(unc_row["prob_good"]),
            prob_bad=float(unc_row["prob_bad"]),
            confidence=float(unc_row["confidence"]),
            predictive_entropy_bits=float(unc_row["predictive_entropy_bits"]),
            decision_boundary_margin=float(unc_row["decision_boundary_margin"]),
            decision=decision,
            human_review_required=(decision == DecisionOutcome.HUMAN_REVIEW),
            thresholds_used=ThresholdsUsed(
                policy_name=policy.name,
                reject_threshold=policy.reject_threshold,
                approve_threshold=policy.approve_threshold,
            ),
            model_name=self.model_name,
            model_version=self.app_cfg.project.version,
            calibration_method=self.calibration_method,
            disclaimer=SIMULATED_DISCLAIMER,
        )

    def predict_batch(self, request: BatchPredictRequest) -> BatchPredictResponse:
        """Run calibrated batch inference with abstention routing summary."""
        self._ensure_loaded()
        policy = self._resolve_policy(request.policy)
        df = self._applicants_to_dataframe(request.applicants)
        probs = predict_positive_probability(self.model, df)
        unc_df = compute_prediction_uncertainty(probs, policy)

        thresholds_used = ThresholdsUsed(
            policy_name=policy.name,
            reject_threshold=policy.reject_threshold,
            approve_threshold=policy.approve_threshold,
        )

        results: list[PredictionResult] = []
        for _, row in unc_df.iterrows():
            decision = DecisionOutcome(str(row["decision"]))
            results.append(
                PredictionResult(
                    prob_good=float(row["prob_good"]),
                    prob_bad=float(row["prob_bad"]),
                    confidence=float(row["confidence"]),
                    predictive_entropy_bits=float(row["predictive_entropy_bits"]),
                    decision_boundary_margin=float(row["decision_boundary_margin"]),
                    decision=decision,
                    human_review_required=(decision == DecisionOutcome.HUMAN_REVIEW),
                    thresholds_used=thresholds_used,
                    model_name=self.model_name,
                    model_version=self.app_cfg.project.version,
                    calibration_method=self.calibration_method,
                    disclaimer=SIMULATED_DISCLAIMER,
                )
            )

        total = len(results)
        approve_count = sum(
            1 for r in results if r.decision == DecisionOutcome.APPROVE_RECOMMENDATION
        )
        reject_count = sum(
            1 for r in results if r.decision == DecisionOutcome.REJECT_RECOMMENDATION
        )
        review_count = sum(1 for r in results if r.decision == DecisionOutcome.HUMAN_REVIEW)

        return BatchPredictResponse(
            predictions=results,
            summary=BatchPredictionSummary(
                total=total,
                approve_count=approve_count,
                reject_count=reject_count,
                human_review_count=review_count,
                human_review_rate=round(review_count / max(total, 1), 4),
            ),
            model_name=self.model_name,
            model_version=self.app_cfg.project.version,
            disclaimer=SIMULATED_DISCLAIMER,
        )

    def explain_applicant(self, request: ExplainRequest) -> ExplainResponse:
        """Compute local SHAP feature contributions for a single applicant."""
        self._ensure_loaded()
        policy = self._resolve_policy(request.policy)
        df = self._applicants_to_dataframe([request.applicant])
        bg = self.x_background if self.x_background is not None else df

        shap_local = explain_single_instance(
            model=self.model,
            model_name=self.model_name,
            x_background=bg,
            x_instance=df,
            top_k=request.top_k,
        )
        prob_good = float(shap_local["predicted_prob_good"])
        unc_row = compute_prediction_uncertainty([prob_good], policy).iloc[0]
        decision = DecisionOutcome(str(unc_row["decision"]))

        return ExplainResponse(
            predicted_prob_good=prob_good,
            decision=decision,
            human_review_required=(decision == DecisionOutcome.HUMAN_REVIEW),
            base_value=float(shap_local["base_value"]),
            explainer_type=str(shap_local["explainer_type"]),
            top_positive_contributors=[
                ShapContributionItem(**item) for item in shap_local["top_positive_contributors"]
            ],
            top_negative_contributors=[
                ShapContributionItem(**item) for item in shap_local["top_negative_contributors"]
            ],
            top_contributions=[
                ShapContributionItem(**item) for item in shap_local["top_contributions"]
            ],
            model_name=self.model_name,
            model_version=self.app_cfg.project.version,
            disclaimer=f"{SIMULATED_DISCLAIMER} {SHAP_DISCLAIMER}",
        )

    def evaluate_decision_policy(
        self,
        request: PolicyEvaluateRequest,
    ) -> PolicyEvaluateResponse:
        """Simulate custom abstention thresholds and hypothetical costs on cached split."""
        self._ensure_loaded()
        if request.split not in self.split_cache:
            raise ModelNotLoadedError(f"Cached evaluation split '{request.split}' is unavailable.")

        y_true, y_prob = self.split_cache[request.split]
        policy = AbstentionPolicy(
            name=f"simulated_{request.split}",
            approve_threshold=request.approve_threshold,
            reject_threshold=request.reject_threshold,
        )
        costs = CostAssumptions(
            false_positive_cost=request.false_positive_cost,
            false_negative_cost=request.false_negative_cost,
            human_review_cost=request.human_review_cost,
            automated_decision_cost=request.automated_decision_cost,
            max_review_rate=request.max_review_rate,
        )
        metrics = evaluate_policy_cost(y_true=y_true, y_prob=y_prob, policy=policy, costs=costs)

        return PolicyEvaluateResponse(
            split=request.split,
            policy_name=str(metrics["policy_name"]),
            approve_threshold=float(metrics["approve_threshold"]),
            reject_threshold=float(metrics["reject_threshold"]),
            total_count=int(metrics["total_count"]),
            approve_count=int(metrics["approve_count"]),
            reject_count=int(metrics["reject_count"]),
            auto_decision_count=int(metrics["auto_decision_count"]),
            human_review_count=int(metrics["human_review_count"]),
            overall_coverage=float(metrics["overall_coverage"]),
            human_review_rate=float(metrics["human_review_rate"]),
            auto_decision_accuracy=metrics["auto_decision_accuracy"],
            auto_decision_precision=metrics["auto_decision_precision"],
            auto_decision_recall=metrics["auto_decision_recall"],
            auto_decision_f1=metrics["auto_decision_f1"],
            error_rate=metrics["error_rate"],
            false_approval_rate=metrics["false_approval_rate"],
            false_rejection_rate=metrics["false_rejection_rate"],
            expected_decision_cost=float(metrics["expected_decision_cost"]),
            total_expected_cost=float(metrics["total_expected_cost"]),
            meets_capacity_constraint=bool(metrics["meets_capacity_constraint"]),
            model_version=self.app_cfg.project.version,
            disclaimer=f"{SIMULATED_DISCLAIMER} {COST_DISCLAIMER}",
        )
