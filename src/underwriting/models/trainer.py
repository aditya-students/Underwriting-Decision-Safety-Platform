"""Model training, stratified cross-validation, validation comparison, and persistence."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from underwriting.evaluation.metrics import (
    evaluate_model_on_dataset,
    plot_model_comparison,
)
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.models.registry import (
    build_candidate_estimators,
    wrap_estimator_in_pipeline,
)
from underwriting.utils.config import (
    AppConfig,
    ModelConfig,
    get_project_root,
    load_app_config,
    load_model_config,
)
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


def cross_validate_pipeline(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_seed: int = 42,
) -> dict[str, float]:
    """Run leakage-safe stratified cross-validation inside the full pipeline."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "neg_brier": "neg_brier_score",
    }
    start = time.perf_counter()
    results = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )
    cv_time = time.perf_counter() - start
    return {
        "cv_roc_auc_mean": round(float(np.mean(results["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(results["test_roc_auc"])), 4),
        "cv_pr_auc_mean": round(float(np.mean(results["test_pr_auc"])), 4),
        "cv_f1_mean": round(float(np.mean(results["test_f1"])), 4),
        "cv_brier_mean": round(float(-np.mean(results["test_neg_brier"])), 4),
        "cv_time_seconds": round(cv_time, 3),
    }


def train_and_compare_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    app_cfg: AppConfig | None = None,
    model_cfg: ModelConfig | None = None,
    include_engineered_features: bool = True,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, Any]]:
    """Train baseline + 5 candidate models on train, evaluate on validation only.

    The held-out test set is intentionally excluded from this step.
    """
    resolved_app_cfg = app_cfg or load_app_config()
    resolved_model_cfg = model_cfg or load_model_config()
    root = root_dir or get_project_root()
    seed = resolved_app_cfg.project.random_seed

    estimators = build_candidate_estimators(resolved_model_cfg, random_seed=seed)
    models_dir = root / resolved_app_cfg.paths.artifacts_dir / "models" / "baseline"
    reports_dir = root / resolved_app_cfg.paths.reports_dir
    figures_dir = root / resolved_app_cfg.paths.reports_dir / "figures" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    val_probabilities: dict[str, np.ndarray] = {}

    for model_name, estimator in estimators.items():
        cv_pipeline = wrap_estimator_in_pipeline(
            estimator,
            include_engineered_features=include_engineered_features,
        )
        cv_metrics = cross_validate_pipeline(
            cv_pipeline,
            x_train=x_train,
            y_train=y_train,
            n_splits=resolved_model_cfg.cross_validation.n_splits,
            random_seed=seed,
        )

        fit_pipeline = wrap_estimator_in_pipeline(
            estimator,
            include_engineered_features=include_engineered_features,
        )
        fit_start = time.perf_counter()
        fit_pipeline.fit(x_train, y_train)
        fit_time = time.perf_counter() - fit_start

        val_metrics, y_val_prob = evaluate_model_on_dataset(fit_pipeline, x_val, y_val)
        artifact_path = models_dir / f"{model_name}.joblib"
        joblib.dump(fit_pipeline, artifact_path)

        trained_pipelines[model_name] = fit_pipeline
        val_probabilities[model_name] = y_val_prob

        row: dict[str, Any] = {
            "model_name": model_name,
            **cv_metrics,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "fit_time_seconds": round(fit_time, 4),
            "artifact_path": str(artifact_path),
        }
        rows.append(row)
        logger.info(
            "Model=%s | cv_auc=%.4f | val_auc=%.4f | val_pr_auc=%.4f | val_brier=%.4f | time=%.3fs",
            model_name,
            cv_metrics["cv_roc_auc_mean"],
            val_metrics["roc_auc"],
            val_metrics["pr_auc"],
            val_metrics["brier_score"],
            fit_time,
        )

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values(by=["val_roc_auc", "val_pr_auc"], ascending=[False, False])
        .reset_index(drop=True)
    )

    chart_paths = plot_model_comparison(
        comparison_df=comparison_df,
        val_probabilities=val_probabilities,
        y_val=y_val,
        figures_dir=figures_dir,
        filename_prefix="baseline",
    )

    csv_path = reports_dir / "model_comparison_baseline.csv"
    json_path = reports_dir / "model_comparison_baseline.json"
    md_path = reports_dir / "model_comparison_baseline.md"

    comparison_df.to_csv(csv_path, index=False)
    best_model_name = str(comparison_df.iloc[0]["model_name"])
    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "random_seed": seed,
        "evaluation_split": "validation_only",
        "test_set_untouched": True,
        "class_imbalance_handling": (
            "Preserved natural 70/30 class priors (class_weight=None) so predicted "
            "probabilities remain aligned with empirical base rates prior to calibration."
        ),
        "best_validation_model_by_roc_auc": best_model_name,
        "models": comparison_df.to_dict(orient="records"),
        "figures": [str(p) for p in chart_paths],
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_table_rows = "\n".join(
        f"| `{r['model_name']}` | {r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f} | "
        f"{r['val_roc_auc']:.4f} | {r['val_pr_auc']:.4f} | {r['val_f1_score']:.4f} | "
        f"{r['val_brier_score']:.4f} | {r['val_log_loss']:.4f} | {r['fit_time_seconds']:.3f}s |"
        for r in comparison_df.to_dict(orient="records")
    )
    markdown = f"""# Phase 5 Baseline Model Comparison (Validation Split Only)

> **Leakage & Selection Note:** Models were evaluated via {resolved_model_cfg.cross_validation.n_splits}-fold stratified cross-validation on `X_train` (`n={len(x_train)}`) and compared on `X_val` (`n={len(x_val)}`). The held-out test set remains untouched.

## Summary
- **Random Seed:** `{seed}`
- **Top Validation Model (by ROC-AUC):** `{best_model_name}`
- **Imbalance Policy:** Preserved empirical `70/30` class priors (`class_weight=None`) rather than synthetic oversampling to avoid distorting probability calibration; simpler linear models are evaluated on equal footing against tree ensembles.

## Validation Comparison Table
| Model | CV ROC-AUC (Mean ± Std) | Val ROC-AUC | Val PR-AUC | Val F1 | Val Brier Score | Val Log Loss | Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|
{md_table_rows}
"""
    md_path.write_text(markdown, encoding="utf-8")

    return comparison_df, trained_pipelines, summary_payload


def run_baseline_training_pipeline(
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, Any]]:
    """Load frozen train/val splits and train + compare all Phase 5 models."""
    cfg = load_app_config()
    root = root_dir or get_project_root()
    splits = load_splits(root / cfg.paths.processed_dir / "splits")
    x_train, y_train, x_val, y_val, _, _ = extract_split_xy(splits)
    return train_and_compare_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        app_cfg=cfg,
        root_dir=root,
    )
