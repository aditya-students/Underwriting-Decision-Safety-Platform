"""API tests for Phase 12 FastAPI backend using TestClient."""

import json
import logging

import pytest
from app.api.main import create_app
from app.api.services.model_service import UnderwritingModelService
from fastapi.testclient import TestClient


def _sample_applicant_payload() -> dict[str, object]:
    """Return a valid synthetic applicant payload matching German Credit schema."""
    return {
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


def test_health_model_info_metrics_and_swagger_docs() -> None:
    """Verify /health, /model-info, /metrics, and /docs with loaded artifacts."""
    with TestClient(create_app()) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "healthy"
        assert health["model_loaded"] is True
        assert health["model_version"] == "0.1.0"

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["model_version"] == "0.1.0"
        assert len(info["raw_features"]) == 20
        assert "recommended_cost_optimal" in info["available_policies"]

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200

        def _reject_nonfinite(token: str) -> None:
            raise ValueError(f"Non-standard JSON constant found: {token}")

        metrics_body = json.loads(metrics_resp.text, parse_constant=_reject_nonfinite)
        assert metrics_body["model_version"] == "0.1.0"
        assert "reports" in metrics_body
        assert "drift" in metrics_body["reports"]

        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Underwriting Decision Safety Platform" in ui_resp.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/figures/decision/coverage_vs_quality_curve.png").status_code == 200

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200
        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200


def test_predict_single_and_policy_overrides_and_log_privacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify /predict probabilities, human-review routing, overrides, and clean logs."""
    applicant = _sample_applicant_payload()
    with (
        caplog.at_level(logging.INFO, logger="app.api"),
        TestClient(create_app()) as client,
    ):
        resp = client.post("/predict", json={"applicant": applicant})
        assert resp.status_code == 200
        assert "X-Request-ID" in resp.headers
        body = resp.json()
        assert pytest.approx(1.0, abs=1e-4) == body["prob_good"] + body["prob_bad"]
        assert body["decision"] in {
            "APPROVE_RECOMMENDATION",
            "REJECT_RECOMMENDATION",
            "HUMAN_REVIEW",
        }
        assert body["human_review_required"] == (body["decision"] == "HUMAN_REVIEW")
        assert body["model_version"] == "0.1.0"

        # Force HUMAN_REVIEW via wide uncertainty band
        review_resp = client.post(
            "/predict",
            json={
                "applicant": applicant,
                "policy": {"reject_threshold": 0.01, "approve_threshold": 0.99},
            },
        )
        assert review_resp.status_code == 200
        assert review_resp.json()["decision"] == "HUMAN_REVIEW"
        assert review_resp.json()["human_review_required"] is True

        # Preset policy override
        preset_resp = client.post(
            "/predict",
            json={
                "applicant": applicant,
                "policy": {"policy_name": "high_coverage"},
            },
        )
        assert preset_resp.status_code == 200
        assert preset_resp.json()["thresholds_used"]["policy_name"] == "high_coverage"

    # Structured request logs must never contain sensitive applicant attribute tokens
    combined_logs = " ".join(rec.message for rec in caplog.records)
    assert "A12" not in combined_logs
    assert "personal_status_sex" not in combined_logs


def test_predict_batch_and_invalid_inputs() -> None:
    """Verify /predict/batch summary counts and 422 validation errors on bad inputs."""
    applicant_a = _sample_applicant_payload()
    applicant_b = _sample_applicant_payload()
    applicant_b["checking_account_status"] = "A11"
    applicant_b["duration_months"] = 48
    applicant_b["credit_amount"] = 12000

    with TestClient(create_app()) as client:
        batch_resp = client.post(
            "/predict/batch",
            json={"applicants": [applicant_a, applicant_b]},
        )
        assert batch_resp.status_code == 200
        batch_body = batch_resp.json()
        assert batch_body["summary"]["total"] == 2
        assert (
            batch_body["summary"]["approve_count"]
            + batch_body["summary"]["reject_count"]
            + batch_body["summary"]["human_review_count"]
            == 2
        )

        # Invalid categorical code -> 422
        bad_cat = _sample_applicant_payload()
        bad_cat["purpose"] = "INVALID_CODE"
        assert client.post("/predict", json={"applicant": bad_cat}).status_code == 422

        # Invalid numerical bound (age < 18) -> 422
        bad_age = _sample_applicant_payload()
        bad_age["age_years"] = 14
        assert client.post("/predict", json={"applicant": bad_age}).status_code == 422

        # Empty batch -> 422
        assert client.post("/predict/batch", json={"applicants": []}).status_code == 422

        # Invalid threshold ordering -> 422
        assert (
            client.post(
                "/predict",
                json={
                    "applicant": applicant_a,
                    "policy": {"reject_threshold": 0.85, "approve_threshold": 0.40},
                },
            ).status_code
            == 422
        )


def test_explain_and_decision_policy_evaluate_endpoints() -> None:
    """Verify /explain SHAP output and /decision-policy/evaluate simulation."""
    applicant = _sample_applicant_payload()
    with TestClient(create_app()) as client:
        exp_resp = client.post("/explain", json={"applicant": applicant, "top_k": 8})
        assert exp_resp.status_code == 200
        exp_body = exp_resp.json()
        assert len(exp_body["top_contributions"]) == 8
        assert exp_body["model_version"] == "0.1.0"
        assert "causality" in exp_body["disclaimer"].lower()

        pol_resp = client.post(
            "/decision-policy/evaluate",
            json={
                "approve_threshold": 0.80,
                "reject_threshold": 0.45,
                "false_positive_cost": 5.0,
                "false_negative_cost": 1.0,
                "human_review_cost": 0.5,
                "automated_decision_cost": 0.05,
                "max_review_rate": 0.40,
                "split": "validation",
            },
        )
        assert pol_resp.status_code == 200
        pol_body = pol_resp.json()
        assert pol_body["split"] == "validation"
        assert pol_body["total_count"] == 150
        assert (
            pol_body["approve_count"] + pol_body["reject_count"] + pol_body["human_review_count"]
            == 150
        )
        assert pol_body["model_version"] == "0.1.0"

        # Invalid policy evaluation thresholds -> 422
        assert (
            client.post(
                "/decision-policy/evaluate",
                json={"approve_threshold": 0.40, "reject_threshold": 0.70},
            ).status_code
            == 422
        )


def test_unloaded_model_returns_503() -> None:
    """Requests made when model is not loaded must return 503 Service Unavailable."""
    unloaded_service = UnderwritingModelService()
    app_unloaded = create_app(service=unloaded_service, load_on_startup=False)
    with TestClient(app_unloaded) as client:
        assert client.get("/health").status_code == 503
        assert (
            client.post("/predict", json={"applicant": _sample_applicant_payload()}).status_code
            == 503
        )
        assert client.get("/model-info").status_code == 503
