"""Cost-sensitive abstention policy optimization under review-capacity constraints."""

import json
from dataclasses import asdict, dataclass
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
import seaborn as sns

from underwriting.decision.abstention import (
    AbstentionPolicy,
    build_named_policies,
    evaluate_abstention_policy,
)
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

COST_DISCLAIMER = (
    "All decision costs are hypothetical demonstration assumptions inspired by the "
    "German Credit 5:1 cost asymmetry, NOT real financial loss or operational estimates."
)


@dataclass(frozen=True)
class CostAssumptions:
    """Configurable hypothetical decision and operational cost assumptions."""

    false_positive_cost: float = 5.0
    false_negative_cost: float = 1.0
    human_review_cost: float = 0.5
    automated_decision_cost: float = 0.05
    max_review_rate: float = 0.40

    def __post_init__(self) -> None:
        costs = (
            self.false_positive_cost,
            self.false_negative_cost,
            self.human_review_cost,
            self.automated_decision_cost,
        )
        if any(cost < 0.0 for cost in costs):
            raise DecisionPolicyError("All cost parameters must be non-negative.")
        if not (0.0 < self.max_review_rate <= 1.0):
            raise DecisionPolicyError("max_review_rate must lie in (0.0, 1.0].")

    @classmethod
    def from_policy_config(cls, policy_cfg: PolicyConfig) -> "CostAssumptions":
        """Construct CostAssumptions from validated YAML policy configuration."""
        cm = policy_cfg.cost_matrix
        return cls(
            false_positive_cost=cm.false_positive_cost,
            false_negative_cost=cm.false_negative_cost,
            human_review_cost=cm.human_review_cost,
            automated_decision_cost=cm.automated_decision_cost,
            max_review_rate=cm.max_review_rate,
        )


def evaluate_policy_cost(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    policy: AbstentionPolicy,
    costs: CostAssumptions,
) -> dict[str, Any]:
    """Evaluate selective-classification metrics plus expected decision cost."""
    base = evaluate_abstention_policy(y_true=y_true, y_prob=y_prob, policy=policy)
    total_n = int(base["total_count"])

    fp_cost = float(base["false_approval_count"]) * costs.false_positive_cost
    fn_cost = float(base["false_rejection_count"]) * costs.false_negative_cost
    review_cost = float(base["human_review_count"]) * costs.human_review_cost
    auto_ops_cost = float(base["auto_decision_count"]) * costs.automated_decision_cost
    total_cost = fp_cost + fn_cost + review_cost + auto_ops_cost
    expected_cost = total_cost / max(total_n, 1)

    meets_capacity = bool(float(base["human_review_rate"]) <= costs.max_review_rate + 1e-9)

    return {
        **base,
        "review_volume": int(base["human_review_count"]),
        "automated_coverage": float(base["overall_coverage"]),
        "fp_cost_total": round(fp_cost, 4),
        "fn_cost_total": round(fn_cost, 4),
        "human_review_cost_total": round(review_cost, 4),
        "automated_ops_cost_total": round(auto_ops_cost, 4),
        "total_expected_cost": round(total_cost, 4),
        "expected_decision_cost": round(expected_cost, 4),
        "meets_capacity_constraint": meets_capacity,
    }


def optimize_cost_thresholds(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    costs: CostAssumptions,
    approve_grid: np.ndarray | None = None,
    reject_grid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Search threshold combinations on validation data subject to review capacity."""
    app_vals = (
        approve_grid if approve_grid is not None else np.round(np.arange(0.55, 0.96, 0.05), 2)
    )
    rej_vals = reject_grid if reject_grid is not None else np.round(np.arange(0.10, 0.55, 0.05), 2)

    candidates: list[AbstentionPolicy] = [
        AbstentionPolicy.from_confidence_threshold(
            min_confidence=0.50,
            name="no_abstention_baseline",
        )
    ]
    for rej in rej_vals:
        for app in app_vals:
            if rej < app:
                candidates.append(
                    AbstentionPolicy(
                        name=f"grid_r{rej:.2f}_a{app:.2f}",
                        approve_threshold=float(app),
                        reject_threshold=float(rej),
                    )
                )

    evaluated = [
        evaluate_policy_cost(y_true=y_true, y_prob=y_prob, policy=pol, costs=costs)
        for pol in candidates
    ]
    grid_df = pd.DataFrame(evaluated)

    feasible_df = grid_df[grid_df["meets_capacity_constraint"]].copy()
    if feasible_df.empty:
        raise DecisionPolicyError(
            f"No threshold policies satisfy max_review_rate <= {costs.max_review_rate:.2f}."
        )

    feasible_df = feasible_df.sort_values(
        by=["expected_decision_cost", "auto_decision_accuracy", "human_review_rate"],
        ascending=[True, False, True],
        na_position="last",
    ).reset_index(drop=True)

    recommended = feasible_df.iloc[0].to_dict()
    return grid_df, recommended


def _plot_cost_diagnostics(
    grid_df: pd.DataFrame,
    named_df: pd.DataFrame,
    recommended: dict[str, Any],
    costs: CostAssumptions,
    figures_dir: Path,
) -> list[Path]:
    """Generate cost-vs-coverage, quality-vs-cost, and threshold heatmap visuals."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Expected Cost vs Automated Coverage (PNG + HTML)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    feasible = grid_df[grid_df["meets_capacity_constraint"]]
    infeasible = grid_df[~grid_df["meets_capacity_constraint"]]
    ax.scatter(
        infeasible["automated_coverage"] * 100.0,
        infeasible["expected_decision_cost"],
        alpha=0.35,
        color="#bdbdbd",
        label=f"Over Review Capacity (> {costs.max_review_rate:.0%})",
    )
    ax.scatter(
        feasible["automated_coverage"] * 100.0,
        feasible["expected_decision_cost"],
        alpha=0.75,
        color="#4c78a8",
        label=f"Feasible (Review <= {costs.max_review_rate:.0%})",
    )
    ax.scatter(
        float(recommended["automated_coverage"]) * 100.0,
        float(recommended["expected_decision_cost"]),
        color="#d62728",
        s=140,
        marker="*",
        zorder=6,
        label=(
            f"Recommended ({recommended['policy_name']}: "
            f"cost={recommended['expected_decision_cost']:.4f})"
        ),
    )
    ax.set_title("Expected Decision Cost vs. Automated Coverage (Validation Split)")
    ax.set_xlabel("Automated Coverage (%)")
    ax.set_ylabel("Expected Decision Cost per Application (Hypothetical Units)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    cost_cov_png = figures_dir / "cost_vs_coverage_tradeoff.png"
    fig.savefig(cost_cov_png, dpi=150)
    plt.close(fig)
    generated.append(cost_cov_png)

    plot_df = grid_df.copy()
    plot_df["capacity_status"] = np.where(
        plot_df["meets_capacity_constraint"],
        f"Feasible (<= {costs.max_review_rate:.0%} review)",
        f"Over Capacity (> {costs.max_review_rate:.0%} review)",
    )
    plotly_fig = px.scatter(
        plot_df,
        x="automated_coverage",
        y="expected_decision_cost",
        color="capacity_status",
        hover_data=[
            "policy_name",
            "reject_threshold",
            "approve_threshold",
            "human_review_rate",
            "auto_decision_accuracy",
        ],
        title="Expected Decision Cost vs. Automated Coverage (Validation Split)",
        labels={
            "automated_coverage": "Automated Coverage",
            "expected_decision_cost": "Expected Cost / Application",
            "capacity_status": "Capacity Constraint",
        },
    )
    plotly_fig.update_layout(template="plotly_white")
    cost_cov_html = figures_dir / "cost_vs_coverage_tradeoff.html"
    plotly_fig.write_html(str(cost_cov_html), include_plotlyjs="cdn")
    generated.append(cost_cov_html)

    # 2. Quality vs Cost Comparison across Named + Recommended Policies
    compare_df = named_df.copy()
    rec_row = pd.DataFrame([{**recommended, "policy_name": "recommended_optimal"}])
    compare_df = pd.concat([compare_df, rec_row], ignore_index=True)

    fig_q, ax_q = plt.subplots(figsize=(8.5, 5))
    valid_q = compare_df.dropna(subset=["auto_decision_accuracy"])
    ax_q.scatter(
        valid_q["expected_decision_cost"],
        valid_q["auto_decision_accuracy"] * 100.0,
        s=110,
        color="#2ca02c",
    )
    for _, row in valid_q.iterrows():
        ax_q.annotate(
            f"{row['policy_name']} (cov={row['automated_coverage']:.0%})",
            (
                float(row["expected_decision_cost"]),
                float(row["auto_decision_accuracy"]) * 100.0,
            ),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax_q.set_title("Quality vs. Expected Decision Cost Across Policies (Validation Split)")
    ax_q.set_xlabel("Expected Decision Cost per Application (Lower is Better)")
    ax_q.set_ylabel("Auto-Decision Accuracy (%)")
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)
    fig_q.tight_layout()
    q_png = figures_dir / "quality_vs_cost_comparison.png"
    fig_q.savefig(q_png, dpi=150)
    plt.close(fig_q)
    generated.append(q_png)

    # 3. Threshold Grid Heatmap
    grid_only = grid_df[grid_df["policy_name"].str.startswith("grid_")]
    if not grid_only.empty:
        pivot = grid_only.pivot(
            index="reject_threshold",
            columns="approve_threshold",
            values="expected_decision_cost",
        )
        fig_hm, ax_hm = plt.subplots(figsize=(9, 6))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax_hm)
        ax_hm.set_title("Expected Decision Cost by (Reject, Approve) Thresholds")
        ax_hm.set_xlabel("Approve Threshold")
        ax_hm.set_ylabel("Reject Threshold")
        fig_hm.tight_layout()
        hm_png = figures_dir / "cost_threshold_heatmap.png"
        fig_hm.savefig(hm_png, dpi=150)
        plt.close(fig_hm)
        generated.append(hm_png)

    return generated


def run_cost_optimization(
    y_val: np.ndarray | pd.Series | None = None,
    y_val_prob: np.ndarray | None = None,
    costs: CostAssumptions | None = None,
    app_cfg: AppConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Optimize abstention thresholds on validation data under cost & capacity constraints."""
    resolved_app = app_cfg or load_app_config()
    resolved_policy = policy_cfg or load_policy_config()
    resolved_costs = costs or CostAssumptions.from_policy_config(resolved_policy)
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

    grid_df, recommended = optimize_cost_thresholds(
        y_true=y_val_arr,
        y_prob=y_prob_arr,
        costs=resolved_costs,
    )

    named_policies = build_named_policies(resolved_policy)
    named_df = pd.DataFrame(
        [
            evaluate_policy_cost(
                y_true=y_val_arr,
                y_prob=y_prob_arr,
                policy=pol,
                costs=resolved_costs,
            )
            for pol in named_policies
        ]
    )

    # Capacity sensitivity across max_review_rate levels
    capacity_sensitivity: list[dict[str, Any]] = []
    for cap in (0.15, 0.25, 0.40, 0.60, 1.00):
        cap_costs = CostAssumptions(
            false_positive_cost=resolved_costs.false_positive_cost,
            false_negative_cost=resolved_costs.false_negative_cost,
            human_review_cost=resolved_costs.human_review_cost,
            automated_decision_cost=resolved_costs.automated_decision_cost,
            max_review_rate=cap,
        )
        _, cap_rec = optimize_cost_thresholds(
            y_true=y_val_arr,
            y_prob=y_prob_arr,
            costs=cap_costs,
        )
        capacity_sensitivity.append(
            {
                "max_review_rate": cap,
                "recommended_reject_threshold": cap_rec["reject_threshold"],
                "recommended_approve_threshold": cap_rec["approve_threshold"],
                "expected_decision_cost": cap_rec["expected_decision_cost"],
                "human_review_rate": cap_rec["human_review_rate"],
                "automated_coverage": cap_rec["automated_coverage"],
                "auto_decision_accuracy": cap_rec["auto_decision_accuracy"],
            }
        )

    figures_dir = root / resolved_app.paths.decision_figures_dir
    reports_dir = root / resolved_app.paths.reports_dir
    artifacts_models_dir = root / resolved_app.paths.artifacts_dir / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_models_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = _plot_cost_diagnostics(
        grid_df=grid_df,
        named_df=named_df,
        recommended=recommended,
        costs=resolved_costs,
        figures_dir=figures_dir,
    )

    rec_policy_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "optimization_split": "validation_only",
        "test_set_untouched": True,
        "disclaimer": COST_DISCLAIMER,
        "cost_assumptions": asdict(resolved_costs),
        "recommended_policy": {
            "name": "recommended_cost_optimal",
            "approve_threshold": recommended["approve_threshold"],
            "reject_threshold": recommended["reject_threshold"],
            "expected_decision_cost": recommended["expected_decision_cost"],
            "review_volume": recommended["review_volume"],
            "human_review_rate": recommended["human_review_rate"],
            "automated_coverage": recommended["automated_coverage"],
            "auto_decision_accuracy": recommended["auto_decision_accuracy"],
            "false_approval_rate": recommended["false_approval_rate"],
            "false_rejection_rate": recommended["false_rejection_rate"],
        },
        "named_policy_comparison": named_df.to_dict(orient="records"),
        "capacity_sensitivity": capacity_sensitivity,
        "figures": [str(p) for p in figure_paths],
    }

    rec_artifact_path = artifacts_models_dir / "recommended_policy.json"
    rec_artifact_path.write_text(json.dumps(rec_policy_payload, indent=2), encoding="utf-8")

    csv_path = reports_dir / "cost_optimization_report.csv"
    json_path = reports_dir / "cost_optimization_report.json"
    md_path = reports_dir / "cost_optimization_report.md"

    grid_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rec_policy_payload, indent=2), encoding="utf-8")

    named_rows = "\n".join(
        f"| `{r['policy_name']}` | [{r['reject_threshold']:.2f}, {r['approve_threshold']:.2f}] | "
        f"{r['expected_decision_cost']:.4f} | {r['review_volume']} ({r['human_review_rate']:.1%}) | "
        f"{r['automated_coverage']:.1%} | {r['auto_decision_accuracy'] or 'N/A'} | "
        f"{'Yes' if r['meets_capacity_constraint'] else 'No'} |"
        for r in named_df.to_dict(orient="records")
    )
    cap_rows = "\n".join(
        f"| {r['max_review_rate']:.0%} | [{r['recommended_reject_threshold']:.2f}, "
        f"{r['recommended_approve_threshold']:.2f}] | {r['expected_decision_cost']:.4f} | "
        f"{r['human_review_rate']:.1%} | {r['automated_coverage']:.1%} | "
        f"{r['auto_decision_accuracy']} |"
        for r in capacity_sensitivity
    )
    rec = rec_policy_payload["recommended_policy"]
    markdown = f"""# Phase 9 Cost-Sensitive Policy Optimization Report

> **Hypothetical Cost Disclaimer:** {COST_DISCLAIMER} Threshold optimization was performed strictly on `X_val` (`n={len(y_val_arr)}`), keeping `X_test` untouched.

## Hypothetical Cost Assumptions
- **False Positive (Bad Approved):** `{resolved_costs.false_positive_cost}`
- **False Negative (Good Rejected):** `{resolved_costs.false_negative_cost}`
- **Human Review:** `{resolved_costs.human_review_cost}`
- **Automated Decision:** `{resolved_costs.automated_decision_cost}`
- **Max Review Capacity:** `{resolved_costs.max_review_rate:.0%}`

## Recommended Validation Policy
- **Thresholds:** `reject <= {rec["reject_threshold"]:.2f}`, `approve >= {rec["approve_threshold"]:.2f}`
- **Expected Decision Cost / Application:** `{rec["expected_decision_cost"]:.4f}`
- **Review Volume:** `{rec["review_volume"]} / {len(y_val_arr)}` (`{rec["human_review_rate"]:.1%}`)
- **Automated Coverage:** `{rec["automated_coverage"]:.1%}`
- **Auto-Decision Accuracy:** `{rec["auto_decision_accuracy"]}`

## Named Policy Cost Comparison (Validation Split)
| Policy | Review Band | Expected Cost / App | Review Volume (Rate) | Coverage | Auto Accuracy | Within Capacity |
|---|---|---:|---:|---:|---:|---|
{named_rows}

## Review-Capacity Sensitivity Analysis
| Max Capacity | Optimal Band `(reject, approve)` | Expected Cost / App | Review Rate | Coverage | Auto Accuracy |
|---:|---|---:|---:|---:|---:|
{cap_rows}
"""
    md_path.write_text(markdown, encoding="utf-8")

    logger.info(
        "Cost optimization complete | optimal=(%.2f, %.2f) | expected_cost=%.4f | review_rate=%.1f%%",
        rec["reject_threshold"],
        rec["approve_threshold"],
        rec["expected_decision_cost"],
        rec["human_review_rate"] * 100.0,
    )
    return grid_df, named_df, rec_policy_payload
