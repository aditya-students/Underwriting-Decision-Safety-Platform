"""Uncertainty-aware abstention (selective classification) decision engine."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import (
    AppConfig,
    PolicyConfig,
    get_project_root,
    load_app_config,
    load_policy_config,
)
from underwriting.utils.exceptions import DecisionPolicyError
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


class DecisionOutcome(StrEnum):
    """Supported simulated decision-support outcomes."""

    APPROVE_RECOMMENDATION = "APPROVE_RECOMMENDATION"
    REJECT_RECOMMENDATION = "REJECT_RECOMMENDATION"
    HUMAN_REVIEW = "HUMAN_REVIEW"


@dataclass(frozen=True)
class AbstentionPolicy:
    """Threshold configuration routing predictions to Approve, Reject, or Human Review.

    Supports both asymmetric thresholds ``(reject_threshold, approve_threshold)``
    and symmetric confidence-based abstention via ``from_confidence_threshold()``.
    Note: high probability/confidence does NOT guarantee prediction correctness.
    """

    name: str
    approve_threshold: float
    reject_threshold: float
    allow_equality_no_abstention: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.approve_threshold < 1.0) or not (0.0 < self.reject_threshold < 1.0):
            raise DecisionPolicyError(
                "approve_threshold and reject_threshold must lie strictly in (0, 1)."
            )
        if self.allow_equality_no_abstention:
            if self.reject_threshold > self.approve_threshold:
                raise DecisionPolicyError("reject_threshold cannot exceed approve_threshold.")
        elif self.reject_threshold >= self.approve_threshold:
            raise DecisionPolicyError(
                f"reject_threshold ({self.reject_threshold}) must be strictly less than "
                f"approve_threshold ({self.approve_threshold})."
            )

    @classmethod
    def from_confidence_threshold(
        cls,
        min_confidence: float,
        name: str | None = None,
    ) -> "AbstentionPolicy":
        """Build a symmetric confidence-based policy around 0.5.

        A prediction is automated only when ``max(p, 1 - p) >= min_confidence``,
        equivalent to ``approve_threshold = min_confidence`` and
        ``reject_threshold = 1.0 - min_confidence``.
        """
        if not (0.5 <= min_confidence < 1.0):
            raise DecisionPolicyError(
                f"min_confidence must lie in [0.5, 1.0), got {min_confidence}."
            )
        return cls(
            name=name or f"confidence_{min_confidence:.2f}",
            approve_threshold=float(min_confidence),
            reject_threshold=round(1.0 - float(min_confidence), 6),
            allow_equality_no_abstention=(min_confidence == 0.5),
        )


def apply_abstention_policy(
    probabilities: np.ndarray | list[float],
    policy: AbstentionPolicy,
) -> list[DecisionOutcome]:
    """Route calibrated positive-class probabilities into three decision outcomes."""
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 1 or probs.size == 0:
        raise DecisionPolicyError("probabilities must be a non-empty 1D array.")
    if np.any(np.isnan(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise DecisionPolicyError("probabilities must lie within [0.0, 1.0] without NaNs.")

    outcomes: list[DecisionOutcome] = []
    for prob in probs:
        if prob >= policy.approve_threshold:
            outcomes.append(DecisionOutcome.APPROVE_RECOMMENDATION)
        elif prob <= policy.reject_threshold:
            outcomes.append(DecisionOutcome.REJECT_RECOMMENDATION)
        else:
            outcomes.append(DecisionOutcome.HUMAN_REVIEW)
    return outcomes


def compute_prediction_uncertainty(
    probabilities: np.ndarray | list[float],
    policy: AbstentionPolicy,
) -> pd.DataFrame:
    """Compute confidence, review distance margin, and decision recommendation per sample."""
    probs = np.asarray(probabilities, dtype=float)
    decisions = apply_abstention_policy(probs, policy)
    confidence = np.maximum(probs, 1.0 - probs)
    clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
    binary_entropy = -(clipped * np.log2(clipped) + (1.0 - clipped) * np.log2(1.0 - clipped))
    boundary_margin = np.where(
        probs >= policy.approve_threshold,
        probs - policy.approve_threshold,
        np.where(
            probs <= policy.reject_threshold,
            policy.reject_threshold - probs,
            -np.minimum(policy.approve_threshold - probs, probs - policy.reject_threshold),
        ),
    )
    return pd.DataFrame(
        {
            "prob_good": np.round(probs, 6),
            "prob_bad": np.round(1.0 - probs, 6),
            "confidence": np.round(confidence, 6),
            "predictive_entropy_bits": np.round(binary_entropy, 6),
            "decision_boundary_margin": np.round(boundary_margin, 6),
            "decision": [d.value for d in decisions],
        }
    )


def evaluate_abstention_policy(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    policy: AbstentionPolicy,
) -> dict[str, Any]:
    """Compute selective-classification coverage, review rate, and auto-decision quality."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_true_arr.shape[0] != y_prob_arr.shape[0] or y_true_arr.shape[0] == 0:
        raise DecisionPolicyError("y_true and y_prob must be non-empty and equal length.")

    decisions = apply_abstention_policy(y_prob_arr, policy)
    decision_arr = np.asarray([d.value for d in decisions])

    approve_mask = decision_arr == DecisionOutcome.APPROVE_RECOMMENDATION.value
    reject_mask = decision_arr == DecisionOutcome.REJECT_RECOMMENDATION.value
    review_mask = decision_arr == DecisionOutcome.HUMAN_REVIEW.value
    auto_mask = approve_mask | reject_mask

    total_n = int(len(y_true_arr))
    approve_n = int(np.sum(approve_mask))
    reject_n = int(np.sum(reject_mask))
    review_n = int(np.sum(review_mask))
    auto_n = int(np.sum(auto_mask))

    overall_coverage = round(auto_n / total_n, 4)
    human_review_rate = round(review_n / total_n, 4)

    if auto_n == 0:
        return {
            "policy_name": policy.name,
            "approve_threshold": policy.approve_threshold,
            "reject_threshold": policy.reject_threshold,
            "total_count": total_n,
            "approve_count": 0,
            "reject_count": 0,
            "auto_decision_count": 0,
            "human_review_count": review_n,
            "overall_coverage": 0.0,
            "human_review_rate": 1.0,
            "approve_rate": 0.0,
            "reject_rate": 0.0,
            "auto_decision_accuracy": None,
            "auto_decision_precision": None,
            "auto_decision_recall": None,
            "auto_decision_f1": None,
            "error_rate": None,
            "false_approval_count": 0,
            "false_rejection_count": 0,
            "false_approval_rate": None,
            "false_rejection_rate": None,
        }

    y_auto_true = y_true_arr[auto_mask]
    y_auto_pred = approve_mask[auto_mask].astype(int)

    false_approvals = int(np.sum((y_auto_pred == 1) & (y_auto_true == 0)))
    false_rejections = int(np.sum((y_auto_pred == 0) & (y_auto_true == 1)))
    auto_acc = float(accuracy_score(y_auto_true, y_auto_pred))
    auto_prec = float(precision_score(y_auto_true, y_auto_pred, zero_division=0))
    auto_rec = float(recall_score(y_auto_true, y_auto_pred, zero_division=0))
    auto_f1 = float(f1_score(y_auto_true, y_auto_pred, zero_division=0))
    error_rate = 1.0 - auto_acc

    return {
        "policy_name": policy.name,
        "approve_threshold": policy.approve_threshold,
        "reject_threshold": policy.reject_threshold,
        "total_count": total_n,
        "approve_count": approve_n,
        "reject_count": reject_n,
        "auto_decision_count": auto_n,
        "human_review_count": review_n,
        "overall_coverage": overall_coverage,
        "human_review_rate": human_review_rate,
        "approve_rate": round(approve_n / total_n, 4),
        "reject_rate": round(reject_n / total_n, 4),
        "auto_decision_accuracy": round(auto_acc, 4),
        "auto_decision_precision": round(auto_prec, 4),
        "auto_decision_recall": round(auto_rec, 4),
        "auto_decision_f1": round(auto_f1, 4),
        "error_rate": round(error_rate, 4),
        "false_approval_count": false_approvals,
        "false_rejection_count": false_rejections,
        "false_approval_rate": round(false_approvals / auto_n, 4),
        "false_rejection_rate": round(false_rejections / auto_n, 4),
    }


def build_named_policies(policy_cfg: PolicyConfig) -> list[AbstentionPolicy]:
    """Build baseline no-abstention policy plus configured named abstention policies."""
    policies = [
        AbstentionPolicy.from_confidence_threshold(
            min_confidence=0.50,
            name="no_abstention_baseline",
        )
    ]
    for policy_name, pair in policy_cfg.abstention.policies.items():
        policies.append(
            AbstentionPolicy(
                name=policy_name,
                approve_threshold=pair.approve_threshold,
                reject_threshold=pair.reject_threshold,
            )
        )
    return policies


def generate_coverage_quality_curve(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    confidence_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep confidence thresholds in [0.50, 0.95] to produce coverage-vs-quality data."""
    grid = (
        confidence_grid if confidence_grid is not None else np.round(np.linspace(0.50, 0.95, 19), 4)
    )
    rows: list[dict[str, Any]] = []
    for conf in grid:
        policy = AbstentionPolicy.from_confidence_threshold(min_confidence=float(conf))
        metrics = evaluate_abstention_policy(y_true=y_true, y_prob=y_prob, policy=policy)
        metrics["min_confidence"] = float(conf)
        rows.append(metrics)
    return pd.DataFrame(rows)


def _plot_abstention_diagnostics(
    curve_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    y_val: np.ndarray,
    y_prob: np.ndarray,
    balanced_policy: AbstentionPolicy,
    figures_dir: Path,
) -> list[Path]:
    """Generate coverage-vs-quality curves, policy comparison, and zone histograms."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    valid_curve = curve_df.dropna(subset=["auto_decision_accuracy", "error_rate"])

    # 1. Coverage vs Quality Curve (PNG + HTML)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        valid_curve["overall_coverage"] * 100.0,
        valid_curve["auto_decision_accuracy"] * 100.0,
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="Auto-Decision Accuracy (%)",
    )
    ax.plot(
        valid_curve["overall_coverage"] * 100.0,
        valid_curve["auto_decision_precision"] * 100.0,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#2ca02c",
        label="Auto-Decision Precision (%)",
    )
    for _, row in policy_df.iterrows():
        if row["auto_decision_accuracy"] is not None:
            ax.scatter(
                float(row["overall_coverage"]) * 100.0,
                float(row["auto_decision_accuracy"]) * 100.0,
                s=90,
                zorder=5,
            )
            ax.annotate(
                str(row["policy_name"]),
                (
                    float(row["overall_coverage"]) * 100.0,
                    float(row["auto_decision_accuracy"]) * 100.0,
                ),
                textcoords="offset points",
                xytext=(5, -10),
                fontsize=8,
            )

    ax.set_title("Coverage vs. Auto-Decision Quality (Validation Split)")
    ax.set_xlabel("Overall Automated Coverage (%)")
    ax.set_ylabel("Quality Score (%)")
    ax.set_xlim(0, 105)
    ax.set_ylim(50, 102)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    cov_png = figures_dir / "coverage_vs_quality_curve.png"
    fig.savefig(cov_png, dpi=150)
    plt.close(fig)
    generated.append(cov_png)

    plotly_cov = go.Figure()
    plotly_cov.add_trace(
        go.Scatter(
            x=valid_curve["overall_coverage"],
            y=valid_curve["auto_decision_accuracy"],
            mode="lines+markers",
            name="Auto-Decision Accuracy",
            text=[
                f"min_conf={c:.2f}, review={r:.1%}"
                for c, r in zip(
                    valid_curve["min_confidence"],
                    valid_curve["human_review_rate"],
                    strict=True,
                )
            ],
        )
    )
    plotly_cov.add_trace(
        go.Scatter(
            x=valid_curve["overall_coverage"],
            y=valid_curve["error_rate"],
            mode="lines+markers",
            name="Automated Error Rate",
        )
    )
    plotly_cov.update_layout(
        title="Coverage vs. Auto-Decision Accuracy & Error Rate (Validation Split)",
        xaxis_title="Overall Automated Coverage",
        yaxis_title="Rate",
        template="plotly_white",
    )
    cov_html = figures_dir / "coverage_vs_quality_curve.html"
    plotly_cov.write_html(str(cov_html), include_plotlyjs="cdn")
    generated.append(cov_html)

    # 2. Policy Comparison Bar Chart (PNG + HTML)
    fig_pol, ax_pol = plt.subplots(figsize=(10.5, 5))
    x_pos = np.arange(len(policy_df))
    width = 0.25
    ax_pol.bar(
        x_pos - width,
        policy_df["overall_coverage"].astype(float),
        width=width,
        label="Coverage",
        color="#4c78a8",
    )
    ax_pol.bar(
        x_pos,
        policy_df["human_review_rate"].astype(float),
        width=width,
        label="Human Review Rate",
        color="#f58518",
    )
    ax_pol.bar(
        x_pos + width,
        policy_df["auto_decision_accuracy"].fillna(0.0).astype(float),
        width=width,
        label="Auto Accuracy",
        color="#54a24b",
    )
    ax_pol.set_xticks(x_pos)
    ax_pol.set_xticklabels(policy_df["policy_name"], rotation=15, ha="right")
    ax_pol.set_ylim(0, 1.08)
    ax_pol.set_title("Abstention Policy Comparison (Validation Split)")
    ax_pol.set_ylabel("Proportion")
    ax_pol.legend(frameon=False)
    ax_pol.spines["top"].set_visible(False)
    ax_pol.spines["right"].set_visible(False)
    fig_pol.tight_layout()
    pol_png = figures_dir / "abstention_policy_comparison.png"
    fig_pol.savefig(pol_png, dpi=150)
    plt.close(fig_pol)
    generated.append(pol_png)

    # 3. Decision Zones Histogram
    fig_zone, ax_zone = plt.subplots(figsize=(9, 4.8))
    ax_zone.hist(
        y_prob[y_val == 1],
        bins=15,
        alpha=0.55,
        color="#1f77b4",
        label="Actual Good (1)",
    )
    ax_zone.hist(
        y_prob[y_val == 0],
        bins=15,
        alpha=0.55,
        color="#d62728",
        label="Actual Bad (0)",
    )
    ax_zone.axvspan(0.0, balanced_policy.reject_threshold, color="#d62728", alpha=0.10)
    ax_zone.axvspan(
        balanced_policy.reject_threshold,
        balanced_policy.approve_threshold,
        color="#ffbf00",
        alpha=0.14,
        label="Human Review Band",
    )
    ax_zone.axvspan(balanced_policy.approve_threshold, 1.0, color="#2ca02c", alpha=0.10)
    ax_zone.axvline(
        balanced_policy.reject_threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Reject <= {balanced_policy.reject_threshold:.2f}",
    )
    ax_zone.axvline(
        balanced_policy.approve_threshold,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.5,
        label=f"Approve >= {balanced_policy.approve_threshold:.2f}",
    )
    ax_zone.set_title(f"Decision Routing Zones ({balanced_policy.name} Policy, Validation Split)")
    ax_zone.set_xlabel("Calibrated Predicted Probability P(good)")
    ax_zone.set_ylabel("Validation Sample Count")
    ax_zone.set_xlim(0, 1)
    ax_zone.legend(fontsize=8.5, frameon=False)
    ax_zone.spines["top"].set_visible(False)
    ax_zone.spines["right"].set_visible(False)
    fig_zone.tight_layout()
    zone_png = figures_dir / "probability_decision_zones.png"
    fig_zone.savefig(zone_png, dpi=150)
    plt.close(fig_zone)
    generated.append(zone_png)

    return generated


def run_abstention_analysis(
    y_val: np.ndarray | pd.Series | None = None,
    y_val_prob: np.ndarray | None = None,
    app_cfg: AppConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate abstention policies and coverage-quality curves on validation split only."""
    resolved_app = app_cfg or load_app_config()
    resolved_policy = policy_cfg or load_policy_config()
    root = root_dir or get_project_root()

    if y_val is None or y_val_prob is None:
        splits = load_splits(root / resolved_app.paths.processed_dir / "splits")
        _, _, x_val_df, y_val_series, _, _ = extract_split_xy(splits)
        cal_model_path = (
            root / resolved_app.paths.artifacts_dir / "models" / "calibrated_model.joblib"
        )
        model = joblib.load(cal_model_path)
        y_val_arr = np.asarray(y_val_series, dtype=int)
        y_prob_arr = predict_positive_probability(model, x_val_df)
    else:
        y_val_arr = np.asarray(y_val, dtype=int)
        y_prob_arr = np.asarray(y_val_prob, dtype=float)

    named_policies = build_named_policies(resolved_policy)
    policy_rows = [
        evaluate_abstention_policy(y_true=y_val_arr, y_prob=y_prob_arr, policy=pol)
        for pol in named_policies
    ]
    policy_df = pd.DataFrame(policy_rows)
    curve_df = generate_coverage_quality_curve(y_true=y_val_arr, y_prob=y_prob_arr)

    balanced_pol = next(
        (p for p in named_policies if p.name == "balanced"),
        named_policies[-1],
    )
    figures_dir = root / resolved_app.paths.decision_figures_dir
    reports_dir = root / resolved_app.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = _plot_abstention_diagnostics(
        curve_df=curve_df,
        policy_df=policy_df,
        y_val=y_val_arr,
        y_prob=y_prob_arr,
        balanced_policy=balanced_pol,
        figures_dir=figures_dir,
    )

    policy_csv = reports_dir / "abstention_policy_report.csv"
    curve_csv = reports_dir / "coverage_quality_curve.csv"
    report_json = reports_dir / "abstention_policy_report.json"
    report_md = reports_dir / "abstention_policy_report.md"

    policy_df.to_csv(policy_csv, index=False)
    curve_df.to_csv(curve_csv, index=False)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "evaluation_split": "validation_only",
        "test_set_untouched": True,
        "n_validation_samples": int(len(y_val_arr)),
        "disclaimer": (
            "Confidence scores and abstention policies are simulated decision-support tools. "
            "High confidence does NOT guarantee prediction correctness."
        ),
        "policies": policy_df.to_dict(orient="records"),
        "coverage_quality_curve": curve_df.to_dict(orient="records"),
        "figures": [str(p) for p in figure_paths],
    }
    report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_rows = "\n".join(
        f"| `{r['policy_name']}` | [{r['reject_threshold']:.2f}, {r['approve_threshold']:.2f}] | "
        f"{r['overall_coverage']:.1%} | {r['human_review_rate']:.1%} | "
        f"{r['auto_decision_accuracy'] if r['auto_decision_accuracy'] is not None else 'N/A'} | "
        f"{r['auto_decision_precision'] if r['auto_decision_precision'] is not None else 'N/A'} | "
        f"{r['auto_decision_recall'] if r['auto_decision_recall'] is not None else 'N/A'} | "
        f"{r['error_rate'] if r['error_rate'] is not None else 'N/A'} | "
        f"{r['false_approval_rate'] if r['false_approval_rate'] is not None else 'N/A'} | "
        f"{r['false_rejection_rate'] if r['false_rejection_rate'] is not None else 'N/A'} |"
        for r in policy_df.to_dict(orient="records")
    )

    markdown = f"""# Phase 8 Uncertainty & Abstention Policy Report

> **Decision-Safety Disclaimer:** Policies were evaluated strictly on `X_val` (`n={len(y_val_arr)}`) using calibrated probabilities; the held-out `test` set remains untouched. Confidence-based abstention reduces automated error rates by deferring ambiguous cases, **not** by guaranteeing correctness on automated decisions.

## Policy Comparison (Validation Split)
| Policy | Review Band `(reject, approve)` | Coverage | Human Review Rate | Auto Accuracy | Auto Precision | Auto Recall | Error Rate | False Approval Rate | False Rejection Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{md_rows}
"""
    report_md.write_text(markdown, encoding="utf-8")

    logger.info(
        "Abstention analysis complete | policies=%d | curve_points=%d",
        len(policy_df),
        len(curve_df),
    )
    return policy_df, curve_df, payload
