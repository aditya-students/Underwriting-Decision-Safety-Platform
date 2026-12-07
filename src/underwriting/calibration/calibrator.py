"""Probability calibration, ECE calculation, reliability diagrams, and reporting."""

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
import plotly.graph_objects as go
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from underwriting.evaluation.metrics import (
    compute_classification_metrics,
    predict_positive_probability,
)
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import (
    AppConfig,
    ModelConfig,
    get_project_root,
    load_app_config,
    load_model_config,
)
from underwriting.utils.exceptions import CalibrationError
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

VALID_CALIBRATION_METHODS = ("uncalibrated", "sigmoid", "isotonic")


def compute_expected_calibration_error(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> tuple[float, float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE), MCE, and bin diagnostics.

    ECE is the weighted average across bins of ``|observed_pos_freq - mean_pred_prob|``,
    weighted by the fraction of samples falling in each bin.

    Args:
        y_true: Binary labels in {0, 1}.
        y_prob: Predicted positive-class probabilities in [0, 1].
        n_bins: Number of probability bins (>= 2).
        strategy: ``'uniform'`` (equal-width bins) or ``'quantile'`` (equal-count bins).

    Returns:
        Tuple of ``(ece, mce, bins_df)``.
    """
    if n_bins < 2:
        raise CalibrationError(f"n_bins must be >= 2, got {n_bins}")

    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if y_true_arr.shape[0] != y_prob_arr.shape[0] or y_true_arr.shape[0] == 0:
        raise CalibrationError("y_true and y_prob must be non-empty and of equal length.")
    if np.any(np.isnan(y_prob_arr)) or np.any((y_prob_arr < 0.0) | (y_prob_arr > 1.0)):
        raise CalibrationError("y_prob values must lie within [0.0, 1.0] without NaNs.")
    if not set(np.unique(y_true_arr)).issubset({0.0, 1.0}):
        raise CalibrationError("y_true must contain only binary values {0, 1}.")

    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(y_prob_arr, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            bin_edges = np.linspace(0.0, 1.0, 2)
    else:
        raise CalibrationError(f"Unsupported binning strategy '{strategy}'.")

    total_n = len(y_true_arr)
    ece = 0.0
    mce = 0.0
    bin_rows: list[dict[str, Any]] = []

    actual_bins = len(bin_edges) - 1
    for idx in range(actual_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == 0:
            mask = (y_prob_arr >= low) & (y_prob_arr <= high)
        else:
            mask = (y_prob_arr > low) & (y_prob_arr <= high)

        count = int(np.sum(mask))
        proportion = count / total_n
        if count > 0:
            mean_pred = float(np.mean(y_prob_arr[mask]))
            obs_freq = float(np.mean(y_true_arr[mask]))
            abs_gap = abs(obs_freq - mean_pred)
            weighted_gap = proportion * abs_gap
            ece += weighted_gap
            mce = max(mce, abs_gap)
        else:
            mean_pred = float("nan")
            obs_freq = float("nan")
            abs_gap = 0.0
            weighted_gap = 0.0

        bin_rows.append(
            {
                "bin_index": idx,
                "bin_lower": round(low, 4),
                "bin_upper": round(high, 4),
                "bin_midpoint": round((low + high) / 2.0, 4),
                "count": count,
                "proportion": round(proportion, 4),
                "mean_predicted_prob": round(mean_pred, 4) if count > 0 else None,
                "observed_positive_freq": round(obs_freq, 4) if count > 0 else None,
                "abs_gap": round(abs_gap, 4),
                "weighted_gap": round(weighted_gap, 6),
            }
        )

    return round(float(ece), 6), round(float(mce), 6), pd.DataFrame(bin_rows)


def evaluate_ece_binning_sensitivity(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    bin_counts: tuple[int, ...] = (5, 10, 15, 20),
) -> pd.DataFrame:
    """Measure how ECE varies across bin counts and uniform vs quantile binning."""
    rows: list[dict[str, Any]] = []
    for n_bins in bin_counts:
        for strategy in ("uniform", "quantile"):
            ece, mce, bins_df = compute_expected_calibration_error(
                y_true=y_true,
                y_prob=y_prob,
                n_bins=n_bins,
                strategy=strategy,
            )
            non_empty = int((bins_df["count"] > 0).sum())
            rows.append(
                {
                    "n_bins_requested": n_bins,
                    "non_empty_bins": non_empty,
                    "strategy": strategy,
                    "ece": ece,
                    "mce": mce,
                }
            )
    return pd.DataFrame(rows)


def fit_calibrated_pipeline(
    base_pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    method: str,
    cv_folds: int = 5,
    random_seed: int = 42,
) -> Any:
    """Fit uncalibrated, sigmoid, or isotonic model strictly on X_train.

    Never uses validation or test labels during calibration fitting.
    """
    if method not in VALID_CALIBRATION_METHODS:
        raise CalibrationError(
            f"Unsupported calibration method '{method}'. Expected one of {VALID_CALIBRATION_METHODS}."
        )

    cloned_base = clone(base_pipeline)
    if method == "uncalibrated":
        cloned_base.fit(x_train, y_train)
        return cloned_base

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    calibrated = CalibratedClassifierCV(
        estimator=cloned_base,
        method=method,
        cv=cv,
        ensemble=True,
    )
    calibrated.fit(x_train, y_train)
    return calibrated


def _plot_reliability_and_distributions(
    y_val: np.ndarray,
    method_probs: dict[str, np.ndarray],
    method_bins: dict[str, pd.DataFrame],
    summary_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate reliability diagrams, probability distributions, and sensitivity charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    colors = {"uncalibrated": "#4c78a8", "sigmoid": "#f58518", "isotonic": "#54a24b"}

    # 1. Reliability Diagram (PNG + HTML)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")

    plotly_rel = go.Figure()
    plotly_rel.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line={"dash": "dash", "color": "gray"},
        )
    )

    for method, bins_df in method_bins.items():
        non_empty = bins_df.dropna(subset=["mean_predicted_prob", "observed_positive_freq"])
        ece_val = float(summary_df.loc[summary_df["method"] == method, "val_ece"].iloc[0])
        brier_val = float(summary_df.loc[summary_df["method"] == method, "val_brier_score"].iloc[0])
        label = f"{method} (ECE={ece_val:.4f}, Brier={brier_val:.4f})"
        ax.plot(
            non_empty["mean_predicted_prob"],
            non_empty["observed_positive_freq"],
            marker="o",
            linewidth=2.0,
            color=colors.get(method, "#333333"),
            label=label,
        )
        plotly_rel.add_trace(
            go.Scatter(
                x=non_empty["mean_predicted_prob"],
                y=non_empty["observed_positive_freq"],
                mode="lines+markers",
                name=label,
                text=[f"count={int(c)}" for c in non_empty["count"]],
                line={"color": colors.get(method, "#333333")},
            )
        )

    ax.set_title("Reliability Diagram (Validation Split)")
    ax.set_xlabel("Mean Predicted Probability (Positive Class = Good)")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    rel_png = figures_dir / "reliability_diagram.png"
    fig.savefig(rel_png, dpi=150)
    plt.close(fig)
    generated.append(rel_png)

    plotly_rel.update_layout(
        title="Reliability Diagram (Validation Split)",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Positive Frequency",
        template="plotly_white",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
    )
    rel_html = figures_dir / "reliability_diagram.html"
    plotly_rel.write_html(str(rel_html), include_plotlyjs="cdn")
    generated.append(rel_html)

    # 2. Predicted Probability Distributions by Method & True Class (PNG + HTML)
    fig_dist, axes = plt.subplots(1, len(method_probs), figsize=(14, 4.5), sharey=True)
    if len(method_probs) == 1:
        axes = [axes]
    for ax_d, (method, probs) in zip(axes, method_probs.items(), strict=True):
        ax_d.hist(
            probs[y_val == 1],
            bins=12,
            alpha=0.6,
            color="#1f77b4",
            label="Actual Good (1)",
        )
        ax_d.hist(
            probs[y_val == 0],
            bins=12,
            alpha=0.6,
            color="#d62728",
            label="Actual Bad (0)",
        )
        ax_d.set_title(f"{method} Probabilities")
        ax_d.set_xlabel("P(good)")
        ax_d.set_xlim(0, 1)
        ax_d.legend(fontsize=8, frameon=False)
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)
    axes[0].set_ylabel("Validation Sample Count")
    fig_dist.suptitle("Predicted Probability Distributions (Validation Split)", y=1.02)
    fig_dist.tight_layout()
    dist_png = figures_dir / "probability_distributions.png"
    fig_dist.savefig(dist_png, dpi=150, bbox_inches="tight")
    plt.close(fig_dist)
    generated.append(dist_png)

    plotly_dist = go.Figure()
    for method, probs in method_probs.items():
        plotly_dist.add_trace(
            go.Histogram(
                x=probs,
                name=method,
                opacity=0.6,
                nbinsx=15,
            )
        )
    plotly_dist.update_layout(
        barmode="overlay",
        title="Predicted Probability Distribution Comparison",
        xaxis_title="Predicted Probability P(good)",
        yaxis_title="Count",
        template="plotly_white",
    )
    dist_html = figures_dir / "probability_distributions.html"
    plotly_dist.write_html(str(dist_html), include_plotlyjs="cdn")
    generated.append(dist_html)

    # 3. Calibration Metrics Comparison Bar Plot
    fig_cmp, ax_cmp = plt.subplots(figsize=(8.5, 4.5))
    x_pos = np.arange(len(summary_df))
    width = 0.25
    ax_cmp.bar(x_pos - width, summary_df["val_brier_score"], width=width, label="Brier Score")
    ax_cmp.bar(x_pos, summary_df["val_ece"], width=width, label="ECE (10 bins)")
    ax_cmp.bar(x_pos + width, summary_df["val_log_loss"], width=width, label="Log Loss")
    ax_cmp.set_xticks(x_pos)
    ax_cmp.set_xticklabels(summary_df["method"])
    ax_cmp.set_title("Validation Calibration Error Comparison (Lower is Better)")
    ax_cmp.set_ylabel("Score")
    ax_cmp.legend(frameon=False)
    ax_cmp.spines["top"].set_visible(False)
    ax_cmp.spines["right"].set_visible(False)
    fig_cmp.tight_layout()
    cmp_png = figures_dir / "calibration_metrics_comparison.png"
    fig_cmp.savefig(cmp_png, dpi=150)
    plt.close(fig_cmp)
    generated.append(cmp_png)

    # 4. ECE Binning Sensitivity Plot
    fig_sens, ax_sens = plt.subplots(figsize=(7.5, 4.5))
    for strategy in ("uniform", "quantile"):
        sub = sensitivity_df[sensitivity_df["strategy"] == strategy]
        ax_sens.plot(
            sub["n_bins_requested"],
            sub["ece"],
            marker="o",
            linewidth=2.0,
            label=f"{strategy} binning",
        )
    ax_sens.set_title("ECE Sensitivity to Bin Count & Strategy (Validation Split)")
    ax_sens.set_xlabel("Number of Bins")
    ax_sens.set_ylabel("Expected Calibration Error (ECE)")
    ax_sens.legend(frameon=False)
    ax_sens.spines["top"].set_visible(False)
    ax_sens.spines["right"].set_visible(False)
    fig_sens.tight_layout()
    sens_png = figures_dir / "ece_binning_sensitivity.png"
    fig_sens.savefig(sens_png, dpi=150)
    plt.close(fig_sens)
    generated.append(sens_png)

    return generated


def calibrate_and_evaluate(
    base_pipeline: Pipeline,
    model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    app_cfg: AppConfig | None = None,
    model_cfg: ModelConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Compare uncalibrated, sigmoid, and isotonic calibration on validation data.

    Calibration models are fitted strictly on ``(X_train, y_train)`` using
    ``CalibratedClassifierCV`` so neither ``X_val`` nor ``X_test`` leaks.
    """
    resolved_app = app_cfg or load_app_config()
    resolved_model = model_cfg or load_model_config()
    root = root_dir or get_project_root()

    seed = resolved_app.project.random_seed
    cv_folds = resolved_model.calibration.cv_folds
    n_bins = resolved_model.calibration.ece_n_bins
    methods = [m for m in resolved_model.calibration.methods if m in VALID_CALIBRATION_METHODS]
    if not methods:
        methods = list(VALID_CALIBRATION_METHODS)

    cal_dir = root / resolved_app.paths.artifacts_dir / "models" / "calibrated"
    reports_dir = root / resolved_app.paths.reports_dir
    figures_dir = root / resolved_app.paths.calibration_figures_dir
    cal_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    calibrated_models: dict[str, Any] = {}
    val_probs: dict[str, np.ndarray] = {}
    bin_tables: dict[str, pd.DataFrame] = {}

    y_val_arr = np.asarray(y_val, dtype=int)

    for method in methods:
        fitted = fit_calibrated_pipeline(
            base_pipeline=base_pipeline,
            x_train=x_train,
            y_train=y_train,
            method=method,
            cv_folds=cv_folds,
            random_seed=seed,
        )
        probs = predict_positive_probability(fitted, x_val)
        metrics = compute_classification_metrics(y_true=y_val_arr, y_prob=probs)
        ece, mce, bins_df = compute_expected_calibration_error(
            y_true=y_val_arr,
            y_prob=probs,
            n_bins=n_bins,
            strategy="uniform",
        )

        artifact_path = cal_dir / f"{model_name}_{method}.joblib"
        joblib.dump(fitted, artifact_path)

        calibrated_models[method] = fitted
        val_probs[method] = probs
        bin_tables[method] = bins_df

        rows.append(
            {
                "model_name": model_name,
                "method": method,
                "val_brier_score": metrics["brier_score"],
                "val_log_loss": metrics["log_loss"],
                "val_ece": ece,
                "val_mce": mce,
                "val_roc_auc": metrics["roc_auc"],
                "val_pr_auc": metrics["pr_auc"],
                "val_accuracy": metrics["accuracy"],
                "val_f1_score": metrics["f1_score"],
                "prob_min": round(float(np.min(probs)), 4),
                "prob_mean": round(float(np.mean(probs)), 4),
                "prob_max": round(float(np.max(probs)), 4),
                "artifact_path": str(artifact_path),
            }
        )
        logger.info(
            "Calibration=%s (%s) | val_brier=%.4f | val_log_loss=%.4f | val_ece=%.4f | val_auc=%.4f",
            model_name,
            method,
            metrics["brier_score"],
            metrics["log_loss"],
            ece,
            metrics["roc_auc"],
        )

    summary_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["val_brier_score", "val_log_loss", "val_ece"], ascending=[True, True, True]
        )
        .reset_index(drop=True)
    )

    best_method = str(summary_df.iloc[0]["method"])
    best_model = calibrated_models[best_method]
    best_model_path = root / resolved_app.paths.artifacts_dir / "models" / "calibrated_model.joblib"
    joblib.dump(best_model, best_model_path)

    sensitivity_df = evaluate_ece_binning_sensitivity(
        y_true=y_val_arr,
        y_prob=val_probs[best_method],
    )

    figure_paths = _plot_reliability_and_distributions(
        y_val=y_val_arr,
        method_probs=val_probs,
        method_bins=bin_tables,
        summary_df=summary_df,
        sensitivity_df=sensitivity_df,
        figures_dir=figures_dir,
    )

    bin_tables_json = {
        method: df_b.to_dict(orient="records") for method, df_b in bin_tables.items()
    }
    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "base_model_name": model_name,
        "selected_calibration_method": best_method,
        "calibrated_model_path": str(best_model_path),
        "calibration_fit_split": "train_only_cv",
        "evaluation_split": "validation_only",
        "test_set_untouched": True,
        "cv_folds": cv_folds,
        "ece_n_bins": n_bins,
        "random_seed": seed,
        "selection_criterion": "Lowest validation Brier Score (Log Loss and ECE tie-breakers)",
        "results": summary_df.to_dict(orient="records"),
        "calibration_bins": bin_tables_json,
        "ece_binning_sensitivity": sensitivity_df.to_dict(orient="records"),
        "ece_limitations": [
            "Binning sensitivity: ECE changes depending on bin count (e.g., 5 vs 10 vs 20) and uniform vs quantile bin edges.",
            "Small-sample variance: With n=150 validation rows, extreme bins contain few observations, making bin frequencies noisy.",
            "Calibration-sharpness blind spot: A constant predictor predicting base rate 0.70 achieves near-zero ECE while having zero discrimination (ROC-AUC=0.50); Brier Score and Log Loss must be evaluated alongside ECE.",
        ],
        "figures": [str(p) for p in figure_paths],
    }

    meta_path = root / resolved_app.paths.artifacts_dir / "models" / "calibration_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    csv_path = reports_dir / "calibration_report.csv"
    json_path = reports_dir / "calibration_report.json"
    md_path = reports_dir / "calibration_report.md"
    summary_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    md_rows = "\n".join(
        f"| `{r['method']}` | {r['val_brier_score']:.4f} | {r['val_log_loss']:.4f} | "
        f"{r['val_ece']:.4f} | {r['val_mce']:.4f} | {r['val_roc_auc']:.4f} |"
        for r in summary_df.to_dict(orient="records")
    )
    sens_rows = "\n".join(
        f"| {int(r['n_bins_requested'])} | `{r['strategy']}` | {int(r['non_empty_bins'])} | "
        f"{r['ece']:.4f} | {r['mce']:.4f} |"
        for r in sensitivity_df.to_dict(orient="records")
    )
    lim_lines = "\n".join(f"- {lim}" for lim in metadata["ece_limitations"])

    markdown = f"""# Phase 7 Probability Calibration & Reliability Report

> **Leakage Prevention Note:** Calibration mappings (`sigmoid`, `isotonic`) were fitted strictly on `X_train` (`n={len(x_train)}`) via `{cv_folds}`-fold stratified `CalibratedClassifierCV`. All metrics below were computed on `X_val` (`n={len(x_val)}`), keeping `X_test` untouched.

## Summary
- **Base Model:** `{model_name}`
- **Selected Calibration Method:** `{best_method}` (lowest validation Brier Score)
- **ECE Configuration:** `{n_bins}` uniform bins

## Calibration Comparison (Validation Split)
| Method | Brier Score | Log Loss | ECE | MCE | ROC-AUC |
|---|---:|---:|---:|---:|---:|
{md_rows}

## ECE Binning Sensitivity (`{best_method}` on Validation Split)
| Requested Bins | Strategy | Non-Empty Bins | ECE | MCE |
|---:|---|---:|---:|---:|
{sens_rows}

## Limitations of Expected Calibration Error (ECE)
{lim_lines}
"""
    md_path.write_text(markdown, encoding="utf-8")

    return summary_df, calibrated_models, metadata


def run_calibration_pipeline(
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load selected Phase 6 tuned model and run Phase 7 calibration comparison."""
    cfg = load_app_config()
    root = root_dir or get_project_root()

    selected_path = root / cfg.paths.artifacts_dir / "models" / "selected_model.json"
    selected_meta = json.loads(selected_path.read_text(encoding="utf-8"))
    model_name = str(selected_meta["model_name"])
    base_pipeline: Pipeline = joblib.load(selected_meta["artifact_path"])

    splits = load_splits(root / cfg.paths.processed_dir / "splits")
    x_train, y_train, x_val, y_val, _, _ = extract_split_xy(splits)

    return calibrate_and_evaluate(
        base_pipeline=base_pipeline,
        model_name=model_name,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        app_cfg=cfg,
        root_dir=root,
    )
