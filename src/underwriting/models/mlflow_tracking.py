"""MLflow experiment tracking, artifact logging, and reproducible run comparison."""

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from underwriting.utils.config import AppConfig, get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_tracking_uri(raw_uri: str, root_dir: Path) -> str:
    """Resolve MLflow tracking URI, mapping local directory names to SQLite stores."""
    if raw_uri.startswith(("http://", "https://", "sqlite://", "file://", "postgresql://")):
        return raw_uri
    target_path = (root_dir / raw_uri).resolve()
    target_path.mkdir(parents=True, exist_ok=True)
    db_path = (target_path / "mlflow.db").as_posix()
    return f"sqlite:///{db_path}"


def _flatten_metrics(prefix: str, payload: dict[str, Any]) -> dict[str, float]:
    """Extract numeric scalar metrics from a dictionary for MLflow logging."""
    metrics: dict[str, float] = {}
    for key, val in payload.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            metrics[f"{prefix}{key}"] = float(val)
    return metrics


def log_underwriting_experiments(
    app_cfg: AppConfig | None = None,
    tracking_uri_override: str | None = None,
    experiment_name_override: str | None = None,
    root_dir: Path | None = None,
) -> pd.DataFrame:
    """Log tuned candidate runs and the final calibrated model run to MLflow."""
    cfg = app_cfg or load_app_config()
    root = root_dir or get_project_root()

    tracking_uri = resolve_tracking_uri(
        tracking_uri_override or cfg.mlflow.tracking_uri,
        root_dir=root,
    )
    experiment_name = experiment_name_override or cfg.mlflow.experiment_name

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    reports_dir = root / cfg.paths.reports_dir
    models_dir = root / cfg.paths.artifacts_dir / "models"

    tuned_report_path = reports_dir / "model_comparison_tuned.json"
    cal_meta_path = models_dir / "calibration_metadata.json"
    rec_pol_path = models_dir / "recommended_policy.json"
    test_eval_path = reports_dir / "final_test_evaluation.json"
    model_card_path = reports_dir / "model_card.json"

    tuned_report = (
        json.loads(tuned_report_path.read_text(encoding="utf-8"))
        if tuned_report_path.is_file()
        else {}
    )
    cal_meta = (
        json.loads(cal_meta_path.read_text(encoding="utf-8")) if cal_meta_path.is_file() else {}
    )
    rec_pol = json.loads(rec_pol_path.read_text(encoding="utf-8")) if rec_pol_path.is_file() else {}
    test_eval = (
        json.loads(test_eval_path.read_text(encoding="utf-8")) if test_eval_path.is_file() else {}
    )

    logged_run_ids: list[str] = []

    for model_row in tuned_report.get("models", []):
        model_name = str(model_row["model_name"])
        with mlflow.start_run(run_name=f"tuned_{model_name}") as run:
            mlflow.set_tags(
                {
                    "stage": "phase6_tuned_candidate",
                    "model_name": model_name,
                    "model_version": cfg.project.version,
                    "dataset": cfg.dataset.name,
                }
            )
            best_params = json.loads(str(model_row.get("best_params_json", "{}")))
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "model_version": cfg.project.version,
                    "random_seed": cfg.project.random_seed,
                    "cv_folds": tuned_report.get("cv_folds", 5),
                    **best_params,
                }
            )

            metric_dict = _flatten_metrics("", model_row)
            mlflow.log_metrics(metric_dict)

            artifact_file = Path(str(model_row.get("artifact_path", "")))
            if artifact_file.is_file():
                mlflow.log_artifact(str(artifact_file), artifact_path="model_joblib")
            logged_run_ids.append(run.info.run_id)

    # Log the final selected, calibrated, and policy-bound candidate run
    cal_model_path = Path(str(cal_meta.get("calibrated_model_path", "")))
    if cal_model_path.is_file():
        with mlflow.start_run(run_name="selected_calibrated_pipeline") as run:
            mlflow.set_tags(
                {
                    "stage": "phase11_locked_release_candidate",
                    "model_name": str(cal_meta.get("base_model_name", "unknown")),
                    "calibration_method": str(
                        cal_meta.get("selected_calibration_method", "unknown")
                    ),
                    "model_version": cfg.project.version,
                    "auto_promote": "false",
                }
            )
            pol_cfg = rec_pol.get("recommended_policy", {})
            mlflow.log_params(
                {
                    "model_name": cal_meta.get("base_model_name"),
                    "calibration_method": cal_meta.get("selected_calibration_method"),
                    "model_version": cfg.project.version,
                    "random_seed": cfg.project.random_seed,
                    "approve_threshold": pol_cfg.get("approve_threshold"),
                    "reject_threshold": pol_cfg.get("reject_threshold"),
                }
            )

            cal_results = cal_meta.get("results", [])
            selected_cal_row: dict[str, Any] = next(
                (
                    r
                    for r in cal_results
                    if r.get("method") == cal_meta.get("selected_calibration_method")
                ),
                {},
            )
            metrics_to_log: dict[str, float] = {}
            metrics_to_log.update(_flatten_metrics("cal_", selected_cal_row))
            metrics_to_log.update(
                _flatten_metrics("test_", test_eval.get("test_classification_metrics", {}))
            )
            metrics_to_log.update(
                _flatten_metrics(
                    "test_policy_",
                    test_eval.get("locked_recommended_policy_test_results", {}),
                )
            )
            mlflow.log_metrics(metrics_to_log)

            loaded_model = joblib.load(cal_model_path)
            mlflow.sklearn.log_model(
                loaded_model,
                name="calibrated_model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.compose._column_transformer._RemainderColsList",
                    "underwriting.features.engineering.DomainFeatureEngineer",
                ],
            )
            if model_card_path.is_file():
                mlflow.log_artifact(str(model_card_path), artifact_path="reports")
            logged_run_ids.append(run.info.run_id)

    comparison_df = compare_mlflow_experiments(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        output_dir=reports_dir,
    )
    logger.info(
        "MLflow logging complete | experiment=%s | runs_logged=%d",
        experiment_name,
        len(logged_run_ids),
    )
    return comparison_df


def compare_mlflow_experiments(
    experiment_name: str,
    tracking_uri: str,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Query MLflow runs for ``experiment_name`` and export reproducible comparison."""
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return pd.DataFrame()

    runs_df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.val_roc_auc DESC"],
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        runs_df.to_csv(output_dir / "mlflow_experiment_comparison.csv", index=False)
        runs_df.to_json(
            output_dir / "mlflow_experiment_comparison.json",
            orient="records",
            indent=2,
        )
    return runs_df
