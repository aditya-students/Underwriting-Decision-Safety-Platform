"""Tests for Phase 13 Streamlit dashboard, API client, and frontend decoupling."""

import ast
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from app.api.main import create_app
from app.dashboard.api_client import ApiClientError, UnderwritingApiClient
from app.dashboard.streamlit_app import NAVIGATION_SECTIONS
from fastapi.testclient import TestClient

from underwriting.utils.config import get_project_root

EXPECTED_SECTIONS = [
    "Overview",
    "Dataset Explorer",
    "Model Comparison",
    "Model Performance",
    "Probability Calibration",
    "Coverage vs Quality",
    "Decision Policy Simulator",
    "Cost Optimization",
    "SHAP Explainability",
    "Fairness Diagnostics",
    "Applicant Triage Demo",
    "Data Quality",
    "Drift Monitoring",
    "Model Information",
]


def test_navigation_contains_all_14_required_sections() -> None:
    """Sidebar navigation must include all 14 required dashboard sections."""
    assert NAVIGATION_SECTIONS == EXPECTED_SECTIONS


def test_dashboard_does_not_duplicate_ml_model_logic() -> None:
    """Frontend files must not import sklearn, xgboost, joblib, shap, or fairlearn."""
    forbidden_roots = {"sklearn", "xgboost", "joblib", "shap", "fairlearn"}
    dashboard_dir = get_project_root() / "app" / "dashboard"

    for py_file in dashboard_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots, (
                        f"Forbidden ML import '{alias.name}' in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots, (
                    f"Forbidden ML import '{node.module}' in {py_file}"
                )


def _make_testclient_transport(test_client: TestClient) -> httpx.MockTransport:
    """Adapt FastAPI TestClient into a synchronous httpx.BaseTransport."""

    def _handler(request: httpx.Request) -> httpx.Response:
        resp = test_client.request(
            method=request.method,
            url=request.url.path,
            content=request.content,
            headers=dict(request.headers),
        )
        return httpx.Response(
            status_code=resp.status_code,
            content=resp.content,
            headers=dict(resp.headers),
        )

    return httpx.MockTransport(_handler)


def test_api_client_communicates_over_http_with_fastapi() -> None:
    """UnderwritingApiClient must successfully call all FastAPI endpoints and handle errors."""
    api_app = create_app()
    with TestClient(api_app) as test_client:
        transport = _make_testclient_transport(test_client)
        client = UnderwritingApiClient(base_url="http://testserver", transport=transport)

        health = client.get_health()
        assert health["model_loaded"] is True

        info = client.get_model_info()
        assert info["model_version"] == "0.1.0"

        metrics = client.get_metrics()
        assert "reports" in metrics

        sample_applicant = {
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
        pred = client.predict(sample_applicant)
        assert 0.0 <= pred["prob_good"] <= 1.0

        batch = client.predict_batch([sample_applicant])
        assert batch["summary"]["total"] == 1

        exp = client.explain(sample_applicant, top_k=5)
        assert len(exp["top_contributions"]) == 5

        sim = client.evaluate_decision_policy(
            {
                "approve_threshold": 0.80,
                "reject_threshold": 0.45,
                "split": "validation",
            }
        )
        assert sim["total_count"] == 150


def test_api_client_error_handling_on_unreachable_and_4xx() -> None:
    """HTTP errors and connection errors must raise ApiClientError cleanly."""

    def _error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            raise httpx.ConnectError("Connection refused", request=request)
        return httpx.Response(422, json={"detail": "Validation failed"})

    client = UnderwritingApiClient(
        base_url="http://unreachable",
        transport=httpx.MockTransport(_error_handler),
    )

    with pytest.raises(ApiClientError, match="Unable to reach FastAPI"):
        client.get_health()

    with pytest.raises(ApiClientError, match="422"):
        client.predict({})


def test_streamlit_apptest_renders_sections_without_exception() -> None:
    """Verify Streamlit AppTest runs cleanly against FastAPI ASGI transport."""
    from streamlit.testing.v1 import AppTest

    api_app = create_app()
    app_file = Path(get_project_root() / "app" / "dashboard" / "streamlit_app.py")

    with TestClient(api_app) as test_client:
        asgi_transport = _make_testclient_transport(test_client)
        original_init = UnderwritingApiClient.__init__

        def _patched_init(
            self: UnderwritingApiClient,
            base_url: str | None = None,
            timeout: float = 15.0,
            transport: httpx.BaseTransport | None = None,
        ) -> None:
            original_init(
                self,
                base_url=base_url,
                timeout=timeout,
                transport=transport or asgi_transport,
            )

        with patch.object(UnderwritingApiClient, "__init__", _patched_init):
            at = AppTest.from_file(str(app_file), default_timeout=20)
            at.run()
            assert not at.exception
            assert len(at.title) >= 1

            # Render all 14 navigation sections cleanly without exception
            for section in EXPECTED_SECTIONS:
                at.sidebar.radio[0].set_value(section).run()
                assert not at.exception, f"Section '{section}' raised exception: {at.exception}"

            # Submit Applicant Triage Demo form to verify live /predict + /explain HTTP round-trip
            at.sidebar.radio[0].set_value("Applicant Triage Demo").run()
            assert not at.exception
            at.button[0].click().run()
            assert not at.exception


def test_streamlit_entrypoint_imports_app_without_repo_root_on_sys_path(tmp_path: Path) -> None:
    """Running streamlit_app.py directly must resolve project root without PYTHONPATH."""
    script_path = get_project_root() / "app" / "dashboard" / "streamlit_app.py"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import runpy; ns = runpy.run_path({str(script_path)!r}); assert 'NAVIGATION_SECTIONS' in ns",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Standalone import failed: {result.stderr}"
