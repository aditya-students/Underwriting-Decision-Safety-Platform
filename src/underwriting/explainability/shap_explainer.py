"""SHAP global and local model explainability with multi-model comparison."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.features.preprocessing import (
    get_transformed_feature_names,
    transform_to_dataframe,
)
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import AppConfig, get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

SHAP_DISCLAIMER = (
    "SHAP values quantify feature contributions to this statistical model's output. "
    "They do NOT prove causality and are NOT a legally sufficient adverse-action notice."
)

TREE_ESTIMATOR_TYPES = (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    XGBClassifier,
)


@dataclass(frozen=True)
class ShapResult:
    """Container for computed SHAP values and global importance summary."""

    model_name: str
    explainer_type: str
    feature_names: list[str]
    transformed_x: pd.DataFrame
    shap_values: np.ndarray
    base_values: np.ndarray
    global_importance_df: pd.DataFrame


def _unwrap_pipeline(model: Any) -> Pipeline:
    """Extract a fitted Pipeline from either Pipeline or CalibratedClassifierCV."""
    if isinstance(model, Pipeline):
        return model
    if isinstance(model, CalibratedClassifierCV):
        first_cal = model.calibrated_classifiers_[0]
        if isinstance(first_cal.estimator, Pipeline):
            return first_cal.estimator
    raise TypeError(f"Unsupported model container for SHAP extraction: {type(model)!r}")


def _normalize_binary_shap_values(
    raw_values: Any,
    expected_value: Any,
    n_rows: int,
    n_features: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP values across SHAP versions and binary estimator outputs."""
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[-1], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)

    if arr.ndim == 3:
        arr = arr[:, :, -1]

    if arr.shape != (n_rows, n_features):
        raise ValueError(
            f"Unexpected SHAP array shape {arr.shape}; expected ({n_rows}, {n_features})."
        )

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base_scalar = float(ev_arr[-1])
    else:
        base_scalar = float(expected_value)

    base_values = np.full(n_rows, base_scalar, dtype=float)
    return arr, base_values


def explain_pipeline(
    model: Any,
    model_name: str,
    x_background: pd.DataFrame,
    x_explain: pd.DataFrame,
    max_background: int = 100,
) -> ShapResult:
    """Compute SHAP attributions for a fitted underwriting pipeline."""
    pipeline = _unwrap_pipeline(model)
    preprocessor = pipeline.named_steps["preprocessing"]
    estimator = pipeline.named_steps["classifier"]

    bg_sample = (
        x_background.iloc[:max_background] if len(x_background) > max_background else x_background
    )
    x_bg_t = transform_to_dataframe(preprocessor, bg_sample)
    x_exp_t = transform_to_dataframe(preprocessor, x_explain)
    feature_names = get_transformed_feature_names(preprocessor)

    if isinstance(estimator, LogisticRegression):
        explainer_type = "LinearExplainer"
        explainer = shap.LinearExplainer(estimator, x_bg_t)
        raw_vals = explainer.shap_values(x_exp_t)
        expected = explainer.expected_value
    elif isinstance(estimator, TREE_ESTIMATOR_TYPES):
        explainer_type = "TreeExplainer"
        explainer = shap.TreeExplainer(estimator)
        raw_vals = explainer.shap_values(x_exp_t)
        expected = explainer.expected_value
    else:
        explainer_type = "KernelExplainer"
        bg_summary = shap.kmeans(x_bg_t, min(25, len(x_bg_t)))
        explainer = shap.KernelExplainer(
            lambda data: estimator.predict_proba(data)[:, 1],
            bg_summary,
        )
        raw_vals = explainer.shap_values(x_exp_t)
        expected = explainer.expected_value

    shap_arr, base_arr = _normalize_binary_shap_values(
        raw_values=raw_vals,
        expected_value=expected,
        n_rows=len(x_exp_t),
        n_features=len(feature_names),
    )

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.mean(np.abs(shap_arr), axis=0),
                "mean_shap": np.mean(shap_arr, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["rank"] = np.arange(1, len(importance_df) + 1)

    return ShapResult(
        model_name=model_name,
        explainer_type=explainer_type,
        feature_names=feature_names,
        transformed_x=x_exp_t,
        shap_values=shap_arr,
        base_values=base_arr,
        global_importance_df=importance_df,
    )


def explain_single_instance(
    model: Any,
    model_name: str,
    x_background: pd.DataFrame,
    x_instance: pd.DataFrame,
    top_k: int = 10,
) -> dict[str, Any]:
    """Produce a local SHAP contribution breakdown for a single applicant row."""
    if len(x_instance) != 1:
        raise ValueError(f"x_instance must contain exactly 1 row, got {len(x_instance)}.")

    prob_good = float(predict_positive_probability(model, x_instance)[0])
    shap_res = explain_pipeline(
        model=model,
        model_name=model_name,
        x_background=x_background,
        x_explain=x_instance,
    )
    row_shap = shap_res.shap_values[0]
    row_vals = shap_res.transformed_x.iloc[0]

    contributions: list[dict[str, Any]] = [
        {
            "feature": feat,
            "transformed_value": round(float(row_vals[feat]), 4),
            "shap_value": round(float(val), 6),
            "abs_shap_value": round(abs(float(val)), 6),
        }
        for feat, val in zip(shap_res.feature_names, row_shap, strict=True)
    ]
    sorted_by_abs = sorted(contributions, key=lambda x: x["abs_shap_value"], reverse=True)
    positive = [c for c in sorted_by_abs if c["shap_value"] > 0][:top_k]
    negative = [c for c in sorted_by_abs if c["shap_value"] < 0][:top_k]

    return {
        "model_name": model_name,
        "explainer_type": shap_res.explainer_type,
        "predicted_prob_good": round(prob_good, 6),
        "base_value": round(float(shap_res.base_values[0]), 6),
        "top_positive_contributors": positive,
        "top_negative_contributors": negative,
        "top_contributions": sorted_by_abs[:top_k],
        "disclaimer": SHAP_DISCLAIMER,
    }


def _plot_shap_figures(
    primary_res: ShapResult,
    local_example: dict[str, Any],
    comparison_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate global summary, bar, local contribution, and cross-model comparison plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. SHAP Beeswarm Summary Plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        primary_res.shap_values,
        primary_res.transformed_x,
        max_display=15,
        show=False,
    )
    plt.title(f"SHAP Summary Plot — {primary_res.model_name} ({primary_res.explainer_type})")
    plt.tight_layout()
    beeswarm_png = figures_dir / "shap_summary_beeswarm.png"
    plt.savefig(beeswarm_png, dpi=150, bbox_inches="tight")
    plt.close("all")
    generated.append(beeswarm_png)

    # 2. Global Mean |SHAP| Bar Chart (PNG + HTML)
    top15 = primary_res.global_importance_df.head(15).iloc[::-1]
    fig_bar, ax_bar = plt.subplots(figsize=(9, 6))
    ax_bar.barh(top15["feature"], top15["mean_abs_shap"], color="#4c78a8")
    ax_bar.set_title(f"Top 15 Global Feature Importances — {primary_res.model_name}")
    ax_bar.set_xlabel("Mean |SHAP value|")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    fig_bar.tight_layout()
    bar_png = figures_dir / "shap_global_bar.png"
    fig_bar.savefig(bar_png, dpi=150)
    plt.close(fig_bar)
    generated.append(bar_png)

    plotly_bar = px.bar(
        top15,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title=f"Global SHAP Feature Importance ({primary_res.model_name})",
        labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Transformed Feature"},
    )
    plotly_bar.update_layout(template="plotly_white")
    bar_html = figures_dir / "shap_global_bar.html"
    plotly_bar.write_html(str(bar_html), include_plotlyjs="cdn")
    generated.append(bar_html)

    # 3. Local Prediction Explanation Bar Chart (PNG + HTML)
    local_df = pd.DataFrame(local_example["top_contributions"]).iloc[::-1]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in local_df["shap_value"]]
    fig_loc, ax_loc = plt.subplots(figsize=(9, 5.5))
    ax_loc.barh(local_df["feature"], local_df["shap_value"], color=colors)
    ax_loc.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax_loc.set_title(f"Local SHAP Explanation (P(good)={local_example['predicted_prob_good']:.3f})")
    ax_loc.set_xlabel("SHAP Contribution (+ pushes toward Good, - toward Bad)")
    ax_loc.spines["top"].set_visible(False)
    ax_loc.spines["right"].set_visible(False)
    fig_loc.tight_layout()
    loc_png = figures_dir / "shap_local_explanation.png"
    fig_loc.savefig(loc_png, dpi=150)
    plt.close(fig_loc)
    generated.append(loc_png)

    plotly_loc = px.bar(
        local_df,
        x="shap_value",
        y="feature",
        orientation="h",
        color=np.where(local_df["shap_value"] > 0, "Positive (Good)", "Negative (Bad)"),
        color_discrete_map={"Positive (Good)": "#2ca02c", "Negative (Bad)": "#d62728"},
        title=f"Local SHAP Feature Contributions (P(good)={local_example['predicted_prob_good']:.3f})",
    )
    plotly_loc.update_layout(template="plotly_white")
    loc_html = figures_dir / "shap_local_explanation.html"
    plotly_loc.write_html(str(loc_html), include_plotlyjs="cdn")
    generated.append(loc_html)

    # 4. Cross-Model Normalized SHAP Comparison
    if not comparison_df.empty:
        top_feats = primary_res.global_importance_df.head(10)["feature"].tolist()
        sub_cmp = comparison_df[comparison_df["feature"].isin(top_feats)]
        fig_cmp, ax_cmp = plt.subplots(figsize=(10, 6))
        pivoted = sub_cmp.pivot(
            index="feature",
            columns="model_name",
            values="normalized_importance",
        ).reindex(top_feats[::-1])
        pivoted.plot(kind="barh", ax=ax_cmp)
        ax_cmp.set_title("Normalized Global SHAP Importance Comparison Across Models")
        ax_cmp.set_xlabel("Normalized Importance (Share of Total Mean |SHAP|)")
        ax_cmp.legend(frameon=False)
        ax_cmp.spines["top"].set_visible(False)
        ax_cmp.spines["right"].set_visible(False)
        fig_cmp.tight_layout()
        cmp_png = figures_dir / "shap_model_comparison.png"
        fig_cmp.savefig(cmp_png, dpi=150)
        plt.close(fig_cmp)
        generated.append(cmp_png)

    return generated


def run_shap_analysis(
    app_cfg: AppConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run global, local, and cross-model SHAP explainability on validation split."""
    cfg = app_cfg or load_app_config()
    root = root_dir or get_project_root()

    splits = load_splits(root / cfg.paths.processed_dir / "splits")
    x_train, _, x_val, _, _, _ = extract_split_xy(splits)

    cal_meta_path = root / cfg.paths.artifacts_dir / "models" / "calibration_metadata.json"
    cal_meta = json.loads(cal_meta_path.read_text(encoding="utf-8"))
    primary_name = str(cal_meta["base_model_name"])
    primary_model = joblib.load(cal_meta["calibrated_model_path"])

    primary_res = explain_pipeline(
        model=primary_model,
        model_name=primary_name,
        x_background=x_train,
        x_explain=x_val,
    )

    # Pick an illustrative boundary validation applicant (closest to 0.55) for local explanation
    val_probs = predict_positive_probability(primary_model, x_val)
    example_idx = int(np.argmin(np.abs(val_probs - 0.55)))
    local_example = explain_single_instance(
        model=primary_model,
        model_name=primary_name,
        x_background=x_train,
        x_instance=x_val.iloc[[example_idx]],
        top_k=10,
    )
    local_example["validation_row_index"] = example_idx

    # Cross-model SHAP comparison using tuned tree models where available
    comparison_frames: list[pd.DataFrame] = []
    primary_imp = primary_res.global_importance_df.copy()
    primary_imp["model_name"] = primary_name
    primary_imp["normalized_importance"] = primary_imp["mean_abs_shap"] / max(
        float(primary_imp["mean_abs_shap"].sum()), 1e-12
    )
    comparison_frames.append(primary_imp)

    tuned_dir = root / cfg.paths.artifacts_dir / "models" / "tuned"
    for alt_name in ("random_forest", "xgboost"):
        alt_path = tuned_dir / f"{alt_name}.joblib"
        if alt_name != primary_name and alt_path.is_file():
            alt_model = joblib.load(alt_path)
            alt_res = explain_pipeline(
                model=alt_model,
                model_name=alt_name,
                x_background=x_train,
                x_explain=x_val,
            )
            alt_imp = alt_res.global_importance_df.copy()
            alt_imp["model_name"] = alt_name
            alt_imp["normalized_importance"] = alt_imp["mean_abs_shap"] / max(
                float(alt_imp["mean_abs_shap"].sum()), 1e-12
            )
            comparison_frames.append(alt_imp)

    comparison_df = pd.concat(comparison_frames, ignore_index=True)

    figures_dir = root / cfg.paths.explainability_figures_dir
    reports_dir = root / cfg.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = _plot_shap_figures(
        primary_res=primary_res,
        local_example=local_example,
        comparison_df=comparison_df,
        figures_dir=figures_dir,
    )

    csv_path = reports_dir / "shap_global_importance.csv"
    json_path = reports_dir / "shap_report.json"
    md_path = reports_dir / "shap_report.md"

    comparison_df.to_csv(csv_path, index=False)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "primary_model": primary_name,
        "explainer_type": primary_res.explainer_type,
        "evaluation_split": "validation_only",
        "test_set_untouched": True,
        "disclaimer": SHAP_DISCLAIMER,
        "top_15_global_features": primary_res.global_importance_df.head(15).to_dict(
            orient="records"
        ),
        "local_example": local_example,
        "models_compared": sorted(comparison_df["model_name"].unique().tolist()),
        "figures": [str(p) for p in figure_paths],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    top_rows = "\n".join(
        f"| {int(r['rank'])} | `{r['feature']}` | {r['mean_abs_shap']:.4f} | {r['mean_shap']:+.4f} |"
        for r in primary_res.global_importance_df.head(15).to_dict(orient="records")
    )
    local_rows = "\n".join(
        f"| `{c['feature']}` | {c['transformed_value']:.3f} | {c['shap_value']:+.4f} |"
        for c in local_example["top_contributions"]
    )
    markdown = f"""# Phase 10 SHAP Explainability Report

> **Responsible Explainability Disclaimer:** {SHAP_DISCLAIMER}

## Summary
- **Primary Model Explained:** `{primary_name}` (`{primary_res.explainer_type}`)
- **Cross-Model SHAP Comparison:** `{", ".join(payload["models_compared"])}`
- **Evaluation Split:** `X_val` (`n={len(x_val)}`, `X_test` untouched)

## Top 15 Global Features (`{primary_name}`)
| Rank | Feature | Mean \\|SHAP\\| | Mean Signed SHAP |
|---:|---|---:|---:|
{top_rows}

## Illustrative Local Explanation (Validation Row #{example_idx}, P(good)={local_example["predicted_prob_good"]:.4f})
| Feature | Transformed Value | SHAP Contribution |
|---|---:|---:|
{local_rows}
"""
    md_path.write_text(markdown, encoding="utf-8")
    logger.info(
        "SHAP analysis complete | primary=%s | models_compared=%s",
        primary_name,
        payload["models_compared"],
    )
    return comparison_df, payload
