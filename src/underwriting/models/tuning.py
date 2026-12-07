"""Hyperparameter tuning with RandomizedSearchCV and validation-only selection."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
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


def get_search_spaces() -> dict[str, dict[str, list[Any]]]:
    """Return regularized hyperparameter search spaces for RandomizedSearchCV."""
    return {
        "logistic_regression": {
            "classifier__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            "classifier__solver": ["liblinear"],
            "classifier__penalty": ["l1", "l2"],
            "classifier__class_weight": [None],
        },
        "random_forest": {
            "classifier__n_estimators": [150, 250, 400],
            "classifier__max_depth": [4, 6, 8, 12, None],
            "classifier__min_samples_split": [2, 5, 10, 15],
            "classifier__min_samples_leaf": [1, 2, 4, 8],
            "classifier__max_features": ["sqrt", "log2", 0.3, 0.5],
        },
        "gradient_boosting": {
            "classifier__n_estimators": [80, 120, 160, 220],
            "classifier__learning_rate": [0.02, 0.05, 0.08, 0.1],
            "classifier__max_depth": [2, 3, 4],
            "classifier__min_samples_leaf": [3, 5, 10, 15],
            "classifier__subsample": [0.7, 0.85, 1.0],
        },
        "hist_gradient_boosting": {
            "classifier__max_iter": [80, 120, 180, 250],
            "classifier__learning_rate": [0.02, 0.05, 0.08, 0.1],
            "classifier__max_depth": [3, 4, 5, None],
            "classifier__min_samples_leaf": [10, 20, 35, 50],
            "classifier__l2_regularization": [0.0, 0.1, 1.0, 5.0, 10.0],
        },
        "xgboost": {
            "classifier__n_estimators": [80, 120, 180, 250],
            "classifier__learning_rate": [0.02, 0.05, 0.08, 0.1],
            "classifier__max_depth": [2, 3, 4, 5],
            "classifier__min_child_weight": [1, 3, 5, 10],
            "classifier__subsample": [0.7, 0.85, 1.0],
            "classifier__colsample_bytree": [0.6, 0.8, 1.0],
            "classifier__reg_lambda": [1.0, 3.0, 5.0, 10.0],
            "classifier__reg_alpha": [0.0, 0.1, 1.0, 2.0],
        },
    }


def _sanitize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy scalar types to JSON-serializable Python primitives."""
    cleaned: dict[str, Any] = {}
    for key, val in params.items():
        short_key = key.replace("classifier__", "")
        if isinstance(val, np.integer):
            cleaned[short_key] = int(val)
        elif isinstance(val, np.floating):
            cleaned[short_key] = float(val)
        else:
            cleaned[short_key] = val
    return cleaned


def tune_and_compare_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    app_cfg: AppConfig | None = None,
    model_cfg: ModelConfig | None = None,
    n_iter_override: int | None = None,
    cv_splits_override: int | None = None,
    include_engineered_features: bool = True,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, Any]]:
    """Run RandomizedSearchCV on X_train and select best model using X_val only."""
    resolved_app = app_cfg or load_app_config()
    resolved_model = model_cfg or load_model_config()
    root = root_dir or get_project_root()
    seed = resolved_app.project.random_seed

    n_iter = n_iter_override or resolved_model.tuning.n_iter
    n_splits = cv_splits_override or resolved_model.cross_validation.n_splits
    scoring = resolved_model.cross_validation.scoring

    estimators = build_candidate_estimators(resolved_model, random_seed=seed)
    search_spaces = get_search_spaces()

    tuned_dir = root / resolved_app.paths.artifacts_dir / "models" / "tuned"
    reports_dir = root / resolved_app.paths.reports_dir
    figures_dir = reports_dir / "figures" / "models"
    tuned_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows: list[dict[str, Any]] = []
    tuned_pipelines: dict[str, Pipeline] = {}
    val_probabilities: dict[str, np.ndarray] = {}

    for model_name, estimator in estimators.items():
        base_pipeline = wrap_estimator_in_pipeline(
            estimator,
            include_engineered_features=include_engineered_features,
        )

        if model_name not in search_spaces:
            fit_start = time.perf_counter()
            base_pipeline.fit(x_train, y_train)
            search_time = time.perf_counter() - fit_start
            best_pipeline = base_pipeline
            best_cv_score = 0.5
            best_params: dict[str, Any] = {}
        else:
            param_space = search_spaces[model_name]
            search = RandomizedSearchCV(
                estimator=base_pipeline,
                param_distributions=param_space,
                n_iter=n_iter,
                scoring=scoring,
                cv=cv,
                random_state=seed,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search_start = time.perf_counter()
            search.fit(x_train, y_train)
            search_time = time.perf_counter() - search_start
            best_pipeline = search.best_estimator_
            best_cv_score = float(search.best_score_)
            best_params = _sanitize_params(search.best_params_)

        val_metrics, y_val_prob = evaluate_model_on_dataset(best_pipeline, x_val, y_val)
        artifact_path = tuned_dir / f"{model_name}.joblib"
        joblib.dump(best_pipeline, artifact_path)

        tuned_pipelines[model_name] = best_pipeline
        val_probabilities[model_name] = y_val_prob

        rows.append(
            {
                "model_name": model_name,
                "cv_best_roc_auc": round(best_cv_score, 4),
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "fit_time_seconds": round(search_time, 4),
                "best_params_json": json.dumps(best_params, sort_keys=True),
                "artifact_path": str(artifact_path),
            }
        )
        logger.info(
            "Tuned=%s | cv_best_auc=%.4f | val_auc=%.4f | val_pr_auc=%.4f | val_brier=%.4f | time=%.2fs",
            model_name,
            best_cv_score,
            val_metrics["roc_auc"],
            val_metrics["pr_auc"],
            val_metrics["brier_score"],
            search_time,
        )

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["val_roc_auc", "val_brier_score"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    chart_paths = plot_model_comparison(
        comparison_df=comparison_df,
        val_probabilities=val_probabilities,
        y_val=y_val,
        figures_dir=figures_dir,
        filename_prefix="tuned",
    )

    best_row = comparison_df.iloc[0].to_dict()
    selected_model_name = str(best_row["model_name"])
    selected_payload: dict[str, Any] = {
        "selected_at_utc": datetime.now(UTC).isoformat(),
        "selection_split": "validation_only",
        "test_set_untouched": True,
        "random_seed": seed,
        "selection_criterion": "Highest validation ROC-AUC (lowest Brier Score tie-breaker)",
        "model_name": selected_model_name,
        "artifact_path": str(best_row["artifact_path"]),
        "best_params": json.loads(str(best_row["best_params_json"])),
        "cv_best_roc_auc": float(best_row["cv_best_roc_auc"]),
        "validation_metrics": {
            "roc_auc": float(best_row["val_roc_auc"]),
            "pr_auc": float(best_row["val_pr_auc"]),
            "f1_score": float(best_row["val_f1_score"]),
            "accuracy": float(best_row["val_accuracy"]),
            "precision": float(best_row["val_precision"]),
            "recall": float(best_row["val_recall"]),
            "brier_score": float(best_row["val_brier_score"]),
            "log_loss": float(best_row["val_log_loss"]),
        },
    }
    selected_path = root / resolved_app.paths.artifacts_dir / "models" / "selected_model.json"
    selected_path.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    # Attach baseline comparison deltas if Phase 5 baseline CSV exists
    baseline_csv = reports_dir / "model_comparison_baseline.csv"
    if baseline_csv.is_file():
        baseline_df = pd.read_csv(baseline_csv)[
            ["model_name", "val_roc_auc", "val_brier_score"]
        ].rename(
            columns={
                "val_roc_auc": "baseline_val_roc_auc",
                "val_brier_score": "baseline_val_brier_score",
            }
        )
        comparison_df = comparison_df.merge(baseline_df, on="model_name", how="left")
        comparison_df["delta_val_roc_auc"] = (
            comparison_df["val_roc_auc"] - comparison_df["baseline_val_roc_auc"]
        ).round(4)
        comparison_df["delta_val_brier_score"] = (
            comparison_df["val_brier_score"] - comparison_df["baseline_val_brier_score"]
        ).round(4)

    csv_path = reports_dir / "model_comparison_tuned.csv"
    json_path = reports_dir / "model_comparison_tuned.json"
    md_path = reports_dir / "model_comparison_tuned.md"

    comparison_df.to_csv(csv_path, index=False)
    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "random_seed": seed,
        "tuning_method": resolved_model.tuning.method,
        "n_iter": n_iter,
        "cv_folds": n_splits,
        "evaluation_split": "validation_only",
        "test_set_untouched": True,
        "selected_model": selected_payload,
        "models": comparison_df.to_dict(orient="records"),
        "figures": [str(p) for p in chart_paths],
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_rows = "\n".join(
        f"| `{r['model_name']}` | {r['cv_best_roc_auc']:.4f} | {r['val_roc_auc']:.4f} | "
        f"{r['val_pr_auc']:.4f} | {r['val_f1_score']:.4f} | {r['val_brier_score']:.4f} | "
        f"{r['val_log_loss']:.4f} | {r['fit_time_seconds']:.2f}s |"
        for r in comparison_df.to_dict(orient="records")
    )
    markdown = f"""# Phase 6 Hyperparameter Tuning & Validation Report

> **Selection Discipline:** Hyperparameters were searched using `{resolved_model.tuning.method}` (`n_iter={n_iter}`, `{n_splits}`-fold stratified CV on `X_train`) and ranked strictly on `X_val` (`n={len(x_val)}`). The held-out test set remains untouched.

## Selected Validation Model
- **Model:** `{selected_model_name}`
- **Validation ROC-AUC:** `{selected_payload["validation_metrics"]["roc_auc"]:.4f}`
- **Validation PR-AUC:** `{selected_payload["validation_metrics"]["pr_auc"]:.4f}`
- **Validation Brier Score:** `{selected_payload["validation_metrics"]["brier_score"]:.4f}`
- **Best Parameters:** `{selected_payload["best_params"]}`

## Tuned Model Comparison (Validation Split)
| Model | CV Best ROC-AUC | Val ROC-AUC | Val PR-AUC | Val F1 | Val Brier Score | Val Log Loss | Search Time |
|---|---:|---:|---:|---:|---:|---:|---:|
{md_rows}
"""
    md_path.write_text(markdown, encoding="utf-8")

    return comparison_df, tuned_pipelines, summary_payload


def run_hyperparameter_tuning_pipeline(
    n_iter_override: int | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, Any]]:
    """Load frozen train/val splits and execute Phase 6 hyperparameter tuning."""
    cfg = load_app_config()
    root = root_dir or get_project_root()
    splits = load_splits(root / cfg.paths.processed_dir / "splits")
    x_train, y_train, x_val, y_val, _, _ = extract_split_xy(splits)
    return tune_and_compare_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        app_cfg=cfg,
        n_iter_override=n_iter_override,
        root_dir=root,
    )
