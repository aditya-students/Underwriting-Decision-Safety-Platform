"""Offline batch data drift, prediction drift, and labeled performance monitoring."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from scipy import stats

from underwriting.calibration.calibrator import compute_expected_calibration_error
from underwriting.data.schema import (
    BINARY_TARGET_COLUMN,
    FEATURE_COLUMN_ORDER,
    NUMERICAL_COLUMN_NAMES,
    TARGET_COLUMN,
)
from underwriting.data.validation import validate_german_credit_dataframe
from underwriting.decision.abstention import AbstentionPolicy, evaluate_abstention_policy
from underwriting.evaluation.metrics import (
    compute_classification_metrics,
    predict_positive_probability,
)
from underwriting.features.splitting import load_splits
from underwriting.utils.config import AppConfig, get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

MONITORING_DISCLAIMER = (
    "Offline batch monitoring compares a static reference dataset against discrete incoming "
    "batches. It is NOT real-time streaming telemetry and never auto-retrains or replaces models."
)


def create_reference_dataset(
    app_cfg: AppConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Build reference dataset from X_train with model probabilities and routing decisions."""
    cfg = app_cfg or load_app_config()
    root = root_dir or get_project_root()

    splits = load_splits(root / cfg.paths.processed_dir / "splits")
    train_df = splits.train_df.copy()

    models_dir = root / cfg.paths.artifacts_dir / "models"
    model = joblib.load(models_dir / "calibrated_model.joblib")
    rec_meta = json.loads((models_dir / "recommended_policy.json").read_text(encoding="utf-8"))[
        "recommended_policy"
    ]
    policy = AbstentionPolicy(
        name=str(rec_meta["name"]),
        approve_threshold=float(rec_meta["approve_threshold"]),
        reject_threshold=float(rec_meta["reject_threshold"]),
    )

    x_train = train_df[list(FEATURE_COLUMN_ORDER)]
    probs = predict_positive_probability(model, x_train)
    ref_df = x_train.copy()
    ref_df["predicted_prob_good"] = np.round(probs, 6)
    ref_df["predicted_decision"] = [
        "APPROVE_RECOMMENDATION"
        if p >= policy.approve_threshold
        else ("REJECT_RECOMMENDATION" if p <= policy.reject_threshold else "HUMAN_REVIEW")
        for p in probs
    ]
    if BINARY_TARGET_COLUMN in train_df.columns:
        ref_df[BINARY_TARGET_COLUMN] = train_df[BINARY_TARGET_COLUMN].astype(int)
    if TARGET_COLUMN in train_df.columns:
        ref_df[TARGET_COLUMN] = train_df[TARGET_COLUMN].astype(str)

    monitoring_dir = root / cfg.paths.monitoring_dir
    monitoring_dir.mkdir(parents=True, exist_ok=True)
    ref_path = monitoring_dir / "reference_dataset.parquet"
    ref_df.to_parquet(ref_path, index=False)
    logger.info("Created monitoring reference dataset at %s (%d rows)", ref_path, len(ref_df))
    return ref_df, ref_path


def _parse_evidently_drift(
    evidently_dict: dict[str, Any],
) -> tuple[bool, int, float, list[dict[str, Any]]]:
    """Extract dataset drift summary and per-column drift metrics from Evidently v0.7 dict."""
    metrics_list = evidently_dict.get("metrics", [])
    drifted_count = 0
    drift_share = 0.0
    drift_threshold = 0.5
    feature_drift: list[dict[str, Any]] = []

    for item in metrics_list:
        m_name = str(item.get("metric_name", ""))
        cfg = item.get("config", {})
        val = item.get("value")

        if m_name.startswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted_count = int(round(float(val.get("count", 0.0))))
            drift_share = round(float(val.get("share", 0.0)), 4)
            drift_threshold = float(cfg.get("drift_share", 0.5))
        elif m_name.startswith("ValueDrift"):
            col_name = str(cfg.get("column", ""))
            method = str(cfg.get("method", ""))
            thresh = float(cfg.get("threshold", 0.05))
            score = float(val) if isinstance(val, (int, float)) else 1.0
            is_pvalue = "p_value" in method.lower()
            drifted = score < thresh if is_pvalue else score >= thresh
            feature_drift.append(
                {
                    "column": col_name,
                    "method": method,
                    "threshold": thresh,
                    "score": round(score, 6),
                    "drift_detected": bool(drifted),
                }
            )

    dataset_drift_detected = drift_share >= drift_threshold
    return dataset_drift_detected, drifted_count, drift_share, feature_drift


def _plot_monitoring_summary(
    ref_probs: np.ndarray,
    cur_probs: np.ndarray,
    feature_drift_df: pd.DataFrame,
    batch_name: str,
    figures_dir: Path,
) -> Path:
    """Plot prediction probability distribution shift and per-feature drift scores."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(ref_probs, bins=15, alpha=0.55, density=True, label="Reference", color="#1f77b4")
    axes[0].hist(cur_probs, bins=15, alpha=0.55, density=True, label=batch_name, color="#d62728")
    axes[0].set_title("Prediction Distribution Drift: P(good)")
    axes[0].set_xlabel("Calibrated P(good)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    if not feature_drift_df.empty:
        top_drift = feature_drift_df.sort_values("score", ascending=True).head(12)
        colors = ["#d62728" if d else "#4c78a8" for d in top_drift["drift_detected"]]
        axes[1].barh(top_drift["column"], top_drift["score"], color=colors)
        axes[1].set_title("Lowest Drift Test Scores / p-values (Red = Drift Flagged)")
        axes[1].set_xlabel("Evidently Drift Score / p-value")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    out_png = figures_dir / "feature_and_prediction_drift.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def run_batch_monitoring(
    current_df: pd.DataFrame | None = None,
    batch_name: str = "held_out_test_batch",
    app_cfg: AppConfig | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run offline batch feature drift, prediction drift, quality, and optional labeled eval."""
    cfg = app_cfg or load_app_config()
    root = root_dir or get_project_root()

    ref_path = root / cfg.paths.monitoring_dir / "reference_dataset.parquet"
    if ref_path.is_file():
        ref_df = pd.read_parquet(ref_path)
    else:
        ref_df, _ = create_reference_dataset(app_cfg=cfg, root_dir=root)

    if current_df is None:
        splits = load_splits(root / cfg.paths.processed_dir / "splits")
        cur_raw_df = splits.test_df.copy()
    else:
        cur_raw_df = current_df.copy()

    models_dir = root / cfg.paths.artifacts_dir / "models"
    model = joblib.load(models_dir / "calibrated_model.joblib")
    rec_meta = json.loads((models_dir / "recommended_policy.json").read_text(encoding="utf-8"))[
        "recommended_policy"
    ]
    policy = AbstentionPolicy(
        name=str(rec_meta["name"]),
        approve_threshold=float(rec_meta["approve_threshold"]),
        reject_threshold=float(rec_meta["reject_threshold"]),
    )

    feature_cols = list(FEATURE_COLUMN_ORDER)
    cur_features = cur_raw_df[feature_cols].copy()
    cur_probs = predict_positive_probability(model, cur_features)

    cur_monitor_df = cur_features.copy()
    cur_monitor_df["predicted_prob_good"] = np.round(cur_probs, 6)
    cur_monitor_df["predicted_decision"] = [
        "APPROVE_RECOMMENDATION"
        if p >= policy.approve_threshold
        else ("REJECT_RECOMMENDATION" if p <= policy.reject_threshold else "HUMAN_REVIEW")
        for p in cur_probs
    ]

    monitor_cols = [*feature_cols, "predicted_prob_good"]
    ref_slice = ref_df[monitor_cols].copy()
    cur_slice = cur_monitor_df[monitor_cols].copy()

    evidently_report = Report([DataDriftPreset(), DataSummaryPreset()])
    snapshot = evidently_report.run(current_data=cur_slice, reference_data=ref_slice)

    monitoring_reports_dir = root / cfg.paths.reports_dir / "monitoring"
    monitoring_reports_dir.mkdir(parents=True, exist_ok=True)
    evidently_html_path = monitoring_reports_dir / "evidently_drift_report.html"
    snapshot.save_html(str(evidently_html_path))

    ev_dict = snapshot.dict()
    dataset_drift_detected, drifted_count, drift_share, feature_drift = _parse_evidently_drift(
        ev_dict
    )

    # Explicit KS test for prediction probability distribution drift
    ref_probs = ref_df["predicted_prob_good"].to_numpy(dtype=float)
    ks_stat, ks_p = stats.ks_2samp(ref_probs, cur_probs)
    prediction_drift_detected = bool(ks_p < 0.05)

    # Data quality comparison on batch features
    missing_current = {col: int(cur_features[col].isna().sum()) for col in feature_cols}
    missing_total_current = sum(missing_current.values())
    duplicate_current = int(cur_features.duplicated().sum())

    data_quality_check: dict[str, Any] = {
        "current_rows": int(len(cur_features)),
        "missing_values_total": missing_total_current,
        "duplicate_feature_rows": duplicate_current,
    }
    if TARGET_COLUMN in cur_raw_df.columns:
        dq_report = validate_german_credit_dataframe(
            cur_raw_df[[*feature_cols, TARGET_COLUMN]],
            strict=False,
            allow_missing_features=True,
        )
        data_quality_check["schema_valid"] = dq_report.is_valid
        data_quality_check["invalid_numerical_counts"] = dq_report.invalid_numerical_counts
        data_quality_check["unexpected_categorical_values"] = (
            dq_report.unexpected_categorical_values
        )

    # Performance monitoring only when ground-truth labels are available
    labeled_performance: dict[str, Any] | None = None
    if (
        BINARY_TARGET_COLUMN in cur_raw_df.columns
        and not cur_raw_df[BINARY_TARGET_COLUMN].isna().any()
    ):
        y_cur = cur_raw_df[BINARY_TARGET_COLUMN].to_numpy(dtype=int)
        cls_m = compute_classification_metrics(y_true=y_cur, y_prob=cur_probs)
        ece_val, _, _ = compute_expected_calibration_error(
            y_true=y_cur, y_prob=cur_probs, n_bins=10
        )
        abst_m = evaluate_abstention_policy(y_true=y_cur, y_prob=cur_probs, policy=policy)
        labeled_performance = {
            **cls_m,
            "ece": ece_val,
            "overall_coverage": abst_m["overall_coverage"],
            "human_review_rate": abst_m["human_review_rate"],
            "auto_decision_accuracy": abst_m["auto_decision_accuracy"],
        }
    elif TARGET_COLUMN in cur_raw_df.columns and not cur_raw_df[TARGET_COLUMN].isna().any():
        y_cur = (cur_raw_df[TARGET_COLUMN].astype(str) == "good").astype(int).to_numpy()
        cls_m = compute_classification_metrics(y_true=y_cur, y_prob=cur_probs)
        ece_val, _, _ = compute_expected_calibration_error(
            y_true=y_cur, y_prob=cur_probs, n_bins=10
        )
        abst_m = evaluate_abstention_policy(y_true=y_cur, y_prob=cur_probs, policy=policy)
        labeled_performance = {
            **cls_m,
            "ece": ece_val,
            "overall_coverage": abst_m["overall_coverage"],
            "human_review_rate": abst_m["human_review_rate"],
            "auto_decision_accuracy": abst_m["auto_decision_accuracy"],
        }

    # Numerical mean shift summary for quick inspection
    num_shift = {
        col: {
            "ref_mean": round(float(ref_df[col].mean()), 3),
            "cur_mean": round(float(cur_features[col].mean()), 3),
        }
        for col in NUMERICAL_COLUMN_NAMES
    }

    feature_drift_df = pd.DataFrame(feature_drift)
    chart_path = _plot_monitoring_summary(
        ref_probs=ref_probs,
        cur_probs=cur_probs,
        feature_drift_df=feature_drift_df,
        batch_name=batch_name,
        figures_dir=root / cfg.paths.reports_dir / "figures" / "monitoring",
    )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "monitoring_mode": "offline_batch",
        "disclaimer": MONITORING_DISCLAIMER,
        "batch_name": batch_name,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_monitor_df)),
        "dataset_drift_detected": dataset_drift_detected,
        "n_drifted_features": drifted_count,
        "drift_share": drift_share,
        "prediction_drift_ks_stat": round(float(ks_stat), 4),
        "prediction_drift_p_value": round(float(ks_p), 6),
        "prediction_drift_score": round(float(ks_stat), 4),
        "prediction_drift_detected": prediction_drift_detected,
        "current_human_review_rate": round(
            float((cur_monitor_df["predicted_decision"] == "HUMAN_REVIEW").mean()), 4
        ),
        "data_quality": data_quality_check,
        "numerical_mean_shift": num_shift,
        "feature_drift": feature_drift,
        "labeled_performance": labeled_performance,
        "evidently_html_report": str(evidently_html_path),
        "monitoring_chart": str(chart_path),
    }

    drift_json_path = monitoring_reports_dir / "drift_report.json"
    drift_md_path = monitoring_reports_dir / "drift_report.md"
    drift_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    drift_rows_md = "\n".join(
        f"| `{r['column']}` | `{r['method']}` | {r['score']:.4f} | {r['threshold']} | "
        f"{'YES' if r['drift_detected'] else 'No'} |"
        for r in feature_drift
    )
    perf_block = (
        f"- **ROC-AUC:** `{labeled_performance['roc_auc']}` | **Brier:** `{labeled_performance['brier_score']}` | "
        f"**ECE:** `{labeled_performance['ece']}` | **Auto Accuracy:** `{labeled_performance['auto_decision_accuracy']}`"
        if labeled_performance
        else "- Ground-truth labels not yet available for this batch."
    )

    markdown = f"""# Offline Batch Drift & Monitoring Report

> **Monitoring Scope:** {MONITORING_DISCLAIMER}

## Summary (`{batch_name}`)
- **Reference Rows:** `{len(ref_df)}` | **Current Batch Rows:** `{len(cur_monitor_df)}`
- **Evidently Dataset Drift Detected:** `{dataset_drift_detected}` (`{drifted_count}` columns, share `{drift_share:.1%}`)
- **Prediction Drift (KS Test on P(good)):** `stat={payload["prediction_drift_ks_stat"]:.4f}`, `p={payload["prediction_drift_p_value"]:.6f}`, `detected={prediction_drift_detected}`
- **Batch Human Review Rate:** `{payload["current_human_review_rate"]:.1%}`
- **Data Quality Missing / Duplicates:** `{missing_total_current}` missing / `{duplicate_current}` duplicates

## Labeled Performance Monitoring
{perf_block}

## Per-Column Drift Diagnostics (Evidently)
| Column | Method | Score / p-value | Threshold | Drift Detected |
|---|---|---:|---:|---|
{drift_rows_md}
"""
    drift_md_path.write_text(markdown, encoding="utf-8")
    logger.info(
        "Batch monitoring complete | batch=%s | dataset_drift=%s | pred_drift=%s | drifted_cols=%d",
        batch_name,
        dataset_drift_detected,
        prediction_drift_detected,
        drifted_count,
    )
    return payload
