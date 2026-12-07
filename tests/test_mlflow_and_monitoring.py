"""Tests for Phase 14 MLflow tracking, Evidently drift monitoring, and Docker config."""

import json
from pathlib import Path

import yaml

from underwriting.data.schema import TARGET_COLUMN
from underwriting.features.splitting import load_splits
from underwriting.models.mlflow_tracking import (
    compare_mlflow_experiments,
    log_underwriting_experiments,
    resolve_tracking_uri,
)
from underwriting.monitoring.drift import (
    MONITORING_DISCLAIMER,
    create_reference_dataset,
    run_batch_monitoring,
)
from underwriting.utils.config import get_project_root


def test_resolve_tracking_uri_handles_paths_and_urls(tmp_path: Path) -> None:
    """Relative tracking URIs resolve to sqlite:/// stores; HTTP URIs pass through."""
    assert resolve_tracking_uri("http://localhost:5000", tmp_path) == "http://localhost:5000"
    sqlite_uri = resolve_tracking_uri("mlruns_test", tmp_path)
    assert sqlite_uri.startswith("sqlite:///")
    assert sqlite_uri.endswith("/mlruns_test/mlflow.db")
    assert (tmp_path / "mlruns_test").is_dir()


def test_mlflow_experiment_logging_and_comparison(tmp_path: Path) -> None:
    """Log real Phase 6-11 artifacts into an isolated MLflow tracking store."""
    root = get_project_root()
    isolated_dir = tmp_path / "mlruns"
    isolated_dir.mkdir(parents=True, exist_ok=True)
    isolated_uri = f"sqlite:///{(isolated_dir / 'mlflow.db').resolve().as_posix()}"
    exp_name = "test-underwriting-safety"

    runs_df = log_underwriting_experiments(
        tracking_uri_override=isolated_uri,
        experiment_name_override=exp_name,
        root_dir=root,
    )

    assert len(runs_df) >= 2
    assert "params.model_version" in runs_df.columns
    assert "tags.model_name" in runs_df.columns

    exported_df = compare_mlflow_experiments(
        experiment_name=exp_name,
        tracking_uri=isolated_uri,
        output_dir=tmp_path / "reports",
    )
    assert len(exported_df) == len(runs_df)
    assert (tmp_path / "reports" / "mlflow_experiment_comparison.csv").is_file()
    assert (tmp_path / "reports" / "mlflow_experiment_comparison.json").is_file()


def test_monitoring_reference_and_synthetic_drift_detection(tmp_path: Path) -> None:
    """Verify reference creation, labeled/unlabeled batch monitoring, and synthetic drift."""
    real_root = get_project_root()
    splits = load_splits()

    # Copy required frozen artifacts into tmp_path so workspace artifacts stay isolated
    models_dst = tmp_path / "artifacts" / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("calibrated_model.joblib", "recommended_policy.json"):
        (models_dst / fname).write_bytes((real_root / "artifacts" / "models" / fname).read_bytes())

    splits_dst = tmp_path / "data" / "processed" / "splits"
    splits_dst.mkdir(parents=True, exist_ok=True)
    splits.train_df.to_parquet(splits_dst / "train.parquet", index=False)
    splits.val_df.to_parquet(splits_dst / "val.parquet", index=False)
    splits.test_df.to_parquet(splits_dst / "test.parquet", index=False)
    (splits_dst / "split_metadata.json").write_text(
        json.dumps({"random_seed": 42}), encoding="utf-8"
    )

    ref_df, ref_path = create_reference_dataset(root_dir=tmp_path)
    assert ref_path.is_file()
    assert len(ref_df) == 700
    assert "predicted_prob_good" in ref_df.columns

    # 1. Unlabeled batch (drop targets) -> labeled_performance must be None
    unlabeled_batch = splits.val_df.drop(columns=[TARGET_COLUMN, "credit_risk_binary"])
    unlabeled_report = run_batch_monitoring(
        current_df=unlabeled_batch,
        batch_name="unlabeled_val_batch",
        root_dir=tmp_path,
    )
    assert unlabeled_report["monitoring_mode"] == "offline_batch"
    assert unlabeled_report["disclaimer"] == MONITORING_DISCLAIMER
    assert unlabeled_report["labeled_performance"] is None
    assert Path(unlabeled_report["evidently_html_report"]).is_file()
    assert Path(unlabeled_report["monitoring_chart"]).is_file()

    # 2. Synthetic shifted batch (clearly synthetic) -> must detect dataset & prediction drift
    synthetic_shifted = splits.test_df.copy()
    synthetic_shifted["credit_amount"] = synthetic_shifted["credit_amount"] * 6
    synthetic_shifted["duration_months"] = 72
    synthetic_shifted["checking_account_status"] = "A11"
    synthetic_shifted["credit_history"] = "A30"
    shifted_report = run_batch_monitoring(
        current_df=synthetic_shifted,
        batch_name="synthetic_shifted_batch",
        root_dir=tmp_path,
    )
    assert shifted_report["prediction_drift_detected"] is True
    assert shifted_report["n_drifted_features"] >= 3
    assert shifted_report["labeled_performance"] is not None
    assert (tmp_path / "reports" / "monitoring" / "drift_report.json").is_file()
    assert (tmp_path / "reports" / "monitoring" / "drift_report.md").is_file()


def test_docker_and_compose_configuration_valid() -> None:
    """Verify Dockerfiles, .dockerignore, and docker-compose.yml structure and no secrets."""
    root = get_project_root()
    assert (root / "Dockerfile").is_file()
    assert (root / "Dockerfile.dashboard").is_file()
    assert (root / ".dockerignore").is_file()
    compose_path = root / "docker-compose.yml"
    assert compose_path.is_file()

    compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose_data["services"]
    for required_service in ("api", "dashboard", "mlflow", "postgres"):
        assert required_service in services

    assert "postgres" in services["postgres"].get("profiles", [])
    assert "${POSTGRES_PASSWORD" in str(services["postgres"]["environment"]["POSTGRES_PASSWORD"])
