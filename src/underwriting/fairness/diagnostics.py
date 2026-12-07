"""Fairlearn subgroup diagnostics, calibration-by-group, and abstention disparity checks."""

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
import plotly.express as px
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import accuracy_score, brier_score_loss

from underwriting.calibration.calibrator import compute_expected_calibration_error
from underwriting.data.schema import get_human_readable_label
from underwriting.decision.abstention import (
    AbstentionPolicy,
    DecisionOutcome,
    apply_abstention_policy,
)
from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.features.engineering import derive_age_group
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import (
    AppConfig,
    PolicyConfig,
    get_project_root,
    load_app_config,
    load_policy_config,
)
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

FAIRNESS_DISCLAIMER = (
    "Subgroup diagnostics are exploratory statistical checks on a small historical benchmark "
    "(1994 German Credit). They do NOT certify fairness or establish legal/regulatory compliance."
)


def prepare_sensitive_attributes(x_df: pd.DataFrame) -> pd.DataFrame:
    """Build DataFrame of sensitive/audit attributes without modifying model features."""
    return pd.DataFrame(
        {
            "personal_status_sex": x_df["personal_status_sex"].astype(str),
            "age_group": derive_age_group(x_df["age_years"]),
            "foreign_worker": x_df["foreign_worker"].astype(str),
        },
        index=x_df.index,
    )


def evaluate_attribute_fairness(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    sensitive_series: pd.Series,
    attribute_name: str,
    policy: AbstentionPolicy,
    min_subgroup_size: int = 30,
    classification_threshold: float = 0.5,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate Fairlearn disparities, group calibration, and abstention rates."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= classification_threshold).astype(int)
    sf = sensitive_series.astype(str).reset_index(drop=True)

    decisions = np.asarray([d.value for d in apply_abstention_policy(y_prob_arr, policy)])

    metric_frame = MetricFrame(
        metrics={
            "accuracy": accuracy_score,
            "selection_rate": selection_rate,
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate,
        },
        y_true=y_true_arr,
        y_pred=y_pred_arr,
        sensitive_features=sf,
    )

    dp_diff = float(
        demographic_parity_difference(y_true=y_true_arr, y_pred=y_pred_arr, sensitive_features=sf)
    )
    dp_ratio = float(
        demographic_parity_ratio(y_true=y_true_arr, y_pred=y_pred_arr, sensitive_features=sf)
    )
    eo_diff = float(
        equalized_odds_difference(y_true=y_true_arr, y_pred=y_pred_arr, sensitive_features=sf)
    )

    subgroup_rows: list[dict[str, Any]] = []
    by_group = metric_frame.by_group

    for group_val in by_group.index:
        group_str = str(group_val)
        mask = (sf == group_str).to_numpy()
        count = int(np.sum(mask))
        low_sample_warning = count < min_subgroup_size

        g_y_true = y_true_arr[mask]
        g_y_prob = y_prob_arr[mask]
        g_decisions = decisions[mask]

        review_mask = g_decisions == DecisionOutcome.HUMAN_REVIEW.value
        auto_mask = ~review_mask
        human_review_rate = float(np.mean(review_mask)) if count > 0 else 0.0

        auto_n = int(np.sum(auto_mask))
        if auto_n > 0:
            auto_pred = (
                g_decisions[auto_mask] == DecisionOutcome.APPROVE_RECOMMENDATION.value
            ).astype(int)
            auto_acc: float | None = round(float(accuracy_score(g_y_true[auto_mask], auto_pred)), 4)
        else:
            auto_acc = None

        g_brier = round(float(brier_score_loss(g_y_true, g_y_prob)), 4) if count > 0 else None
        if count >= 2:
            g_ece, _, _ = compute_expected_calibration_error(
                y_true=g_y_true,
                y_prob=g_y_prob,
                n_bins=min(5, count),
                strategy="uniform",
            )
        else:
            g_ece = 0.0

        label = (
            get_human_readable_label(attribute_name, group_str)
            if attribute_name != "age_group"
            else group_str
        )

        subgroup_rows.append(
            {
                "attribute": attribute_name,
                "group": group_str,
                "group_label": label,
                "sample_size": count,
                "low_sample_warning": low_sample_warning,
                "observed_positive_rate": round(float(np.mean(g_y_true)), 4),
                "mean_predicted_prob": round(float(np.mean(g_y_prob)), 4),
                "selection_rate": round(float(by_group.loc[group_val, "selection_rate"]), 4),
                "accuracy": round(float(by_group.loc[group_val, "accuracy"]), 4),
                "false_positive_rate": round(
                    float(by_group.loc[group_val, "false_positive_rate"]), 4
                ),
                "false_negative_rate": round(
                    float(by_group.loc[group_val, "false_negative_rate"]), 4
                ),
                "brier_score": g_brier,
                "ece_5bin": round(float(g_ece), 4),
                "human_review_rate": round(human_review_rate, 4),
                "auto_decision_count": auto_n,
                "auto_decision_accuracy": auto_acc,
            }
        )

    subgroup_df = pd.DataFrame(subgroup_rows)
    reliable_groups = subgroup_df[~subgroup_df["low_sample_warning"]]["group"].tolist()
    if len(reliable_groups) >= 2:
        rel_mask = sf.isin(reliable_groups).to_numpy()
        rel_dp_diff: float | None = round(
            float(
                demographic_parity_difference(
                    y_true=y_true_arr[rel_mask],
                    y_pred=y_pred_arr[rel_mask],
                    sensitive_features=sf[rel_mask],
                )
            ),
            4,
        )
        rel_eo_diff: float | None = round(
            float(
                equalized_odds_difference(
                    y_true=y_true_arr[rel_mask],
                    y_pred=y_pred_arr[rel_mask],
                    sensitive_features=sf[rel_mask],
                )
            ),
            4,
        )
    else:
        rel_dp_diff = None
        rel_eo_diff = None

    small_groups = subgroup_df[subgroup_df["low_sample_warning"]]["group"].tolist()
    warning_msg = (
        f"Subgroup(s) {small_groups} have fewer than min_subgroup_size={min_subgroup_size} samples; "
        "disparity estimates carry high statistical uncertainty."
        if small_groups
        else "All subgroups meet minimum sample-size threshold."
    )

    summary = {
        "attribute": attribute_name,
        "demographic_parity_difference": round(dp_diff, 4),
        "demographic_parity_ratio": round(dp_ratio, 4),
        "equalized_odds_difference": round(eo_diff, 4),
        "reliable_only_demographic_parity_difference": rel_dp_diff,
        "reliable_only_equalized_odds_difference": rel_eo_diff,
        "min_subgroup_size": min_subgroup_size,
        "small_sample_groups": small_groups,
        "uncertainty_warning": warning_msg,
    }
    return summary, subgroup_df


def _plot_fairness_diagnostics(
    all_groups_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate subgroup disparity and calibration-by-group comparison charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    plot_df = all_groups_df.copy()
    plot_df["label_with_n"] = plot_df.apply(
        lambda r: (
            f"{r['attribute']}: {r['group']} (n={int(r['sample_size'])})"
            + (" *" if r["low_sample_warning"] else "")
        ),
        axis=1,
    )

    # 1. Selection Rate, FPR, FNR, Human Review Rate by Group (PNG + HTML)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
    y_pos = np.arange(len(plot_df))
    h = 0.35

    axes[0].barh(y_pos - h / 2, plot_df["selection_rate"], height=h, label="Selection Rate")
    axes[0].barh(y_pos + h / 2, plot_df["human_review_rate"], height=h, label="Human Review Rate")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["label_with_n"], fontsize=8.5)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("Proportion")
    axes[0].set_title("Selection & Human Review Rate (* n < min_subgroup_size)")
    axes[0].legend(frameon=False)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].barh(
        y_pos - h / 2,
        plot_df["false_positive_rate"],
        height=h,
        label="False Positive Rate",
        color="#d62728",
    )
    axes[1].barh(
        y_pos + h / 2,
        plot_df["false_negative_rate"],
        height=h,
        label="False Negative Rate",
        color="#f58518",
    )
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Error Rate")
    axes[1].set_title("FPR & FNR by Subgroup")
    axes[1].legend(frameon=False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    rates_png = figures_dir / "fairness_subgroup_rates.png"
    fig.savefig(rates_png, dpi=150)
    plt.close(fig)
    generated.append(rates_png)

    melted = plot_df.melt(
        id_vars=["label_with_n", "attribute", "sample_size", "low_sample_warning"],
        value_vars=[
            "selection_rate",
            "false_positive_rate",
            "false_negative_rate",
            "human_review_rate",
        ],
        var_name="metric",
        value_name="value",
    )
    plotly_fig = px.bar(
        melted,
        x="value",
        y="label_with_n",
        color="metric",
        barmode="group",
        orientation="h",
        hover_data=["sample_size", "low_sample_warning"],
        title="Subgroup Fairness & Abstention Rates (* denotes small sample warning)",
        labels={"value": "Rate", "label_with_n": "Subgroup"},
    )
    plotly_fig.update_layout(template="plotly_white", height=620)
    rates_html = figures_dir / "fairness_subgroup_rates.html"
    plotly_fig.write_html(str(rates_html), include_plotlyjs="cdn")
    generated.append(rates_html)

    # 2. Calibration & Auto Accuracy by Group
    fig_cal, axes_cal = plt.subplots(1, 2, figsize=(13.5, 6), sharey=True)
    axes_cal[0].barh(
        y_pos - h / 2,
        plot_df["mean_predicted_prob"],
        height=h,
        label="Mean Predicted P(good)",
    )
    axes_cal[0].barh(
        y_pos + h / 2,
        plot_df["observed_positive_rate"],
        height=h,
        label="Observed Good Rate",
    )
    axes_cal[0].set_yticks(y_pos)
    axes_cal[0].set_yticklabels(plot_df["label_with_n"], fontsize=8.5)
    axes_cal[0].set_xlim(0, 1.05)
    axes_cal[0].set_title("Calibration Alignment by Subgroup")
    axes_cal[0].legend(frameon=False)
    axes_cal[0].spines["top"].set_visible(False)
    axes_cal[0].spines["right"].set_visible(False)

    axes_cal[1].barh(
        y_pos,
        plot_df["auto_decision_accuracy"].fillna(0.0),
        height=0.5,
        color="#54a24b",
        label="Auto-Decision Accuracy",
    )
    axes_cal[1].set_xlim(0, 1.05)
    axes_cal[1].set_title("Auto-Decision Accuracy by Subgroup")
    axes_cal[1].legend(frameon=False)
    axes_cal[1].spines["top"].set_visible(False)
    axes_cal[1].spines["right"].set_visible(False)

    fig_cal.tight_layout()
    cal_png = figures_dir / "fairness_calibration_and_accuracy_by_group.png"
    fig_cal.savefig(cal_png, dpi=150)
    plt.close(fig_cal)
    generated.append(cal_png)

    return generated


def run_fairness_diagnostics(
    x_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | pd.Series | None = None,
    y_prob: np.ndarray | None = None,
    policy: AbstentionPolicy | None = None,
    app_cfg: AppConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Fairlearn subgroup diagnostics on validation data using calibrated model & policy."""
    resolved_app = app_cfg or load_app_config()
    resolved_policy_cfg = policy_cfg or load_policy_config()
    root = root_dir or get_project_root()

    if x_eval is None or y_eval is None or y_prob is None:
        splits = load_splits(root / resolved_app.paths.processed_dir / "splits")
        _, _, x_val_df, y_val_series, _, _ = extract_split_xy(splits)
        cal_model_path = (
            root / resolved_app.paths.artifacts_dir / "models" / "calibrated_model.joblib"
        )
        model = joblib.load(cal_model_path)
        eval_x = x_val_df
        eval_y = np.asarray(y_val_series, dtype=int)
        eval_prob = predict_positive_probability(model, eval_x)
    else:
        eval_x = x_eval
        eval_y = np.asarray(y_eval, dtype=int)
        eval_prob = np.asarray(y_prob, dtype=float)

    if policy is None:
        rec_policy_path = (
            root / resolved_app.paths.artifacts_dir / "models" / "recommended_policy.json"
        )
        if rec_policy_path.is_file():
            rec_meta = json.loads(rec_policy_path.read_text(encoding="utf-8"))["recommended_policy"]
            resolved_pol = AbstentionPolicy(
                name=str(rec_meta["name"]),
                approve_threshold=float(rec_meta["approve_threshold"]),
                reject_threshold=float(rec_meta["reject_threshold"]),
            )
        else:
            resolved_pol = AbstentionPolicy(
                name="balanced",
                approve_threshold=resolved_policy_cfg.abstention.default_approve_threshold,
                reject_threshold=resolved_policy_cfg.abstention.default_reject_threshold,
            )
    else:
        resolved_pol = policy

    sensitive_df = prepare_sensitive_attributes(eval_x)
    min_size = resolved_policy_cfg.fairness.min_subgroup_size
    attribute_summaries: list[dict[str, Any]] = []
    subgroup_frames: list[pd.DataFrame] = []

    for attr in resolved_policy_cfg.fairness.sensitive_features:
        if attr in sensitive_df.columns:
            attr_summary, attr_df = evaluate_attribute_fairness(
                y_true=eval_y,
                y_prob=eval_prob,
                sensitive_series=sensitive_df[attr],
                attribute_name=attr,
                policy=resolved_pol,
                min_subgroup_size=min_size,
            )
            attribute_summaries.append(attr_summary)
            subgroup_frames.append(attr_df)

    all_groups_df = pd.concat(subgroup_frames, ignore_index=True)

    figures_dir = root / resolved_app.paths.fairness_figures_dir
    reports_dir = root / resolved_app.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = _plot_fairness_diagnostics(all_groups_df, figures_dir)

    csv_path = reports_dir / "fairness_subgroup_metrics.csv"
    json_path = reports_dir / "fairness_report.json"
    md_path = reports_dir / "fairness_report.md"

    all_groups_df.to_csv(csv_path, index=False)

    limitations = [
        "Historical 1994 German Credit data reflects institutional biases of that era.",
        "personal_status_sex conflates gender and marital status (and A95 female:single has 0 rows).",
        f"Validation split has n={len(eval_x)} rows, so rare subgroups (n < {min_size}) have high variance.",
        "Satisfying any single mathematical fairness criterion (e.g., demographic parity vs equalized odds) cannot simultaneously satisfy all criteria when base rates differ.",
    ]

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "evaluation_split": "validation_only",
        "test_set_untouched": True,
        "n_samples": int(len(eval_x)),
        "min_subgroup_size": min_size,
        "policy": {
            "name": resolved_pol.name,
            "reject_threshold": resolved_pol.reject_threshold,
            "approve_threshold": resolved_pol.approve_threshold,
        },
        "disclaimer": FAIRNESS_DISCLAIMER,
        "limitations": limitations,
        "attribute_disparities": attribute_summaries,
        "subgroup_metrics": all_groups_df.to_dict(orient="records"),
        "figures": [str(p) for p in figure_paths],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    disp_rows = "\n".join(
        f"| `{a['attribute']}` | {a['demographic_parity_difference']:.4f} | "
        f"{a['demographic_parity_ratio']:.4f} | {a['equalized_odds_difference']:.4f} | "
        f"{a['small_sample_groups'] or 'None'} |"
        for a in attribute_summaries
    )
    sub_rows = "\n".join(
        f"| `{r['attribute']}` | `{r['group']}` ({r['group_label']}) | {int(r['sample_size'])} "
        f"{'(LOW N)' if r['low_sample_warning'] else ''} | {r['selection_rate']:.3f} | "
        f"{r['false_positive_rate']:.3f} | {r['false_negative_rate']:.3f} | "
        f"{r['brier_score']:.3f} | {r['human_review_rate']:.1%} | "
        f"{r['auto_decision_accuracy'] if r['auto_decision_accuracy'] is not None else 'N/A'} |"
        for r in all_groups_df.to_dict(orient="records")
    )
    lim_lines = "\n".join(f"- {lim}" for lim in limitations)

    markdown = f"""# Phase 10 Fairness & Subgroup Diagnostics Report

> **Responsible ML Disclaimer:** {FAIRNESS_DISCLAIMER}

## Overview
- **Evaluation Split:** `X_val` (`n={len(eval_x)}`, `X_test` untouched)
- **Abstention Policy Evaluated:** `{resolved_pol.name}` (`reject <= {resolved_pol.reject_threshold:.2f}`, `approve >= {resolved_pol.approve_threshold:.2f}`)
- **Minimum Subgroup Size Threshold:** `{min_size}`

## Fairlearn Disparity Summary (Threshold = 0.50)
| Protected Attribute | Demographic Parity Diff | Demographic Parity Ratio | Equalized Odds Diff | Small-Sample Groups (`n < {min_size}`) |
|---|---:|---:|---:|---|
{disp_rows}

## Subgroup Calibration, Error & Abstention Metrics
| Attribute | Subgroup | Sample Size | Selection Rate | FPR | FNR | Brier | Human Review Rate | Auto Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{sub_rows}

## Dataset & Metric Limitations
{lim_lines}
"""
    md_path.write_text(markdown, encoding="utf-8")

    logger.info(
        "Fairness diagnostics complete | attributes=%d | subgroups=%d",
        len(attribute_summaries),
        len(all_groups_df),
    )
    return all_groups_df, payload
