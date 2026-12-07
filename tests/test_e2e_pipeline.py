"""End-to-end integration test from raw german.data through API serving."""

import shutil
import sys
from pathlib import Path

from app.api.main import create_app
from app.api.services.model_service import UnderwritingModelService
from fastapi.testclient import TestClient

from underwriting.utils.config import get_project_root


def test_full_end_to_end_pipeline_and_api_serving(tmp_path: Path) -> None:
    """Verify full lifecycle runs from clean raw german.data into live FastAPI serving."""
    real_root = get_project_root()

    # Copy raw dataset & configs into an isolated clean workspace
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(real_root / "data" / "raw" / "german.data", raw_dir / "german.data")
    shutil.copy2(real_root / "data" / "raw" / "german.doc", raw_dir / "german.doc")
    shutil.copytree(real_root / "configs", tmp_path / "configs")

    scripts_dir = str(real_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_e2e_pipeline import run_full_pipeline  # noqa: PLC0415

    run_full_pipeline(n_iter=2, root_dir=tmp_path, skip_eda=True)

    # Verify key artifacts and reports exist
    assert (tmp_path / "data" / "processed" / "german_credit_clean.parquet").is_file()
    assert (tmp_path / "artifacts" / "models" / "calibrated_model.joblib").is_file()
    assert (tmp_path / "artifacts" / "models" / "recommended_policy.json").is_file()
    assert (tmp_path / "reports" / "model_card.json").is_file()
    assert (tmp_path / "reports" / "final_test_evaluation.json").is_file()
    assert (tmp_path / "reports" / "monitoring" / "drift_report.json").is_file()

    # Boot FastAPI service strictly from isolated tmp_path artifacts
    service = UnderwritingModelService(root_dir=tmp_path)
    app = create_app(service=service, load_on_startup=True)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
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
        pred_resp = client.post("/predict", json={"applicant": sample_applicant})
        assert pred_resp.status_code == 200
        assert pred_resp.json()["decision"] in {
            "APPROVE_RECOMMENDATION",
            "REJECT_RECOMMENDATION",
            "HUMAN_REVIEW",
        }

        exp_resp = client.post("/explain", json={"applicant": sample_applicant, "top_k": 5})
        assert exp_resp.status_code == 200
        assert len(exp_resp.json()["top_contributions"]) == 5
