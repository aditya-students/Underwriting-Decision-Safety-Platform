"""Decision safety, explainability, fairness, quality, drift, and model info pages."""

import json
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from app.dashboard.api_client import ApiClientError, UnderwritingApiClient
from app.dashboard.components.ui import render_kpi_row, render_safety_banner
from underwriting.utils.config import get_project_root


def render_decision_policy_simulator(
    client: UnderwritingApiClient,
    model_info: dict[str, Any],
) -> None:
    """Section 7: Interactive policy simulator backed by FastAPI POST /decision-policy/evaluate."""
    st.title("Decision Policy Simulator")
    render_safety_banner(
        "Thresholds and hypothetical cost sliders call FastAPI `POST /decision-policy/evaluate` live."
    )

    default_t = model_info.get("default_thresholds", {})
    col1, col2, col3 = st.columns(3)
    with col1:
        reject_t = st.slider(
            "Reject Threshold (<= P(good))",
            min_value=0.05,
            max_value=0.70,
            value=float(default_t.get("reject_threshold", 0.45)),
            step=0.05,
        )
        approve_t = st.slider(
            "Approve Threshold (>= P(good))",
            min_value=0.30,
            max_value=0.95,
            value=float(default_t.get("approve_threshold", 0.80)),
            step=0.05,
        )
    with col2:
        fp_cost = st.number_input(
            "Hypothetical False Approval Cost", min_value=0.0, value=5.0, step=0.5
        )
        fn_cost = st.number_input(
            "Hypothetical False Rejection Cost", min_value=0.0, value=1.0, step=0.5
        )
    with col3:
        rev_cost = st.number_input(
            "Hypothetical Human Review Cost", min_value=0.0, value=0.5, step=0.1
        )
        auto_cost = st.number_input(
            "Hypothetical Auto Decision Cost", min_value=0.0, value=0.05, step=0.05
        )
        max_rev_rate = st.slider(
            "Max Review Capacity", min_value=0.05, max_value=1.0, value=0.40, step=0.05
        )

    split_choice = st.radio(
        "Evaluation Split",
        options=["validation", "test"],
        horizontal=True,
        help="Optimize thresholds on validation; inspect test only for verification.",
    )

    if reject_t >= approve_t:
        st.error("`Reject Threshold` must be strictly less than `Approve Threshold`.")
        return

    with st.spinner("Simulating decision policy via FastAPI..."):
        try:
            res = client.evaluate_decision_policy(
                {
                    "approve_threshold": approve_t,
                    "reject_threshold": reject_t,
                    "false_positive_cost": fp_cost,
                    "false_negative_cost": fn_cost,
                    "human_review_cost": rev_cost,
                    "automated_decision_cost": auto_cost,
                    "max_review_rate": max_rev_rate,
                    "split": split_choice,
                }
            )
        except ApiClientError as exc:
            st.error(str(exc))
            return

    auto_acc = res.get("auto_decision_accuracy")
    false_app = res.get("false_approval_rate")
    render_kpi_row(
        [
            (
                "Automated Coverage",
                f"{res['overall_coverage']:.1%}",
                f"{res['auto_decision_count']} / {res['total_count']} cases",
            ),
            (
                "Human Review Rate",
                f"{res['human_review_rate']:.1%}",
                f"Within capacity: {res['meets_capacity_constraint']}",
            ),
            (
                "Auto Accuracy",
                f"{auto_acc:.1%}" if auto_acc is not None else "N/A",
                f"False approval rate: {false_app:.1%}"
                if false_app is not None
                else "No auto decisions",
            ),
            (
                "Expected Cost / App",
                f"{res['expected_decision_cost']:.4f}",
                f"Total: {res['total_expected_cost']:.2f} (hypothetical)",
            ),
        ]
    )

    counts_fig = px.bar(
        x=["APPROVE_RECOMMENDATION", "HUMAN_REVIEW", "REJECT_RECOMMENDATION"],
        y=[res["approve_count"], res["human_review_count"], res["reject_count"]],
        color=["APPROVE_RECOMMENDATION", "HUMAN_REVIEW", "REJECT_RECOMMENDATION"],
        color_discrete_map={
            "APPROVE_RECOMMENDATION": "#059669",
            "HUMAN_REVIEW": "#d97706",
            "REJECT_RECOMMENDATION": "#dc2626",
        },
        title=f"Simulated Decision Routing Volume ({split_choice} split)",
        labels={"x": "Outcome", "y": "Count"},
    )
    counts_fig.update_layout(showlegend=False, template="plotly_white")
    st.plotly_chart(counts_fig, use_container_width=True)


def render_cost_optimization(metrics_payload: dict[str, Any]) -> None:
    """Section 8: Cost-sensitive threshold optimization and capacity sensitivity."""
    st.title("Cost-Sensitive Policy Optimization")
    cost_rep = metrics_payload.get("reports", {}).get("cost_optimization", {})
    if not cost_rep:
        st.info("Cost optimization report not found. Run `python scripts/optimize_policy.py`.")
        return

    st.warning(cost_rep.get("disclaimer", ""))
    rec = cost_rep.get("recommended_policy", {})
    render_kpi_row(
        [
            (
                "Recommended Band",
                f"[{rec.get('reject_threshold', 0):.2f}, {rec.get('approve_threshold', 0):.2f}]",
                "Validation-selected optimum",
            ),
            (
                "Expected Cost / App",
                f"{rec.get('expected_decision_cost', 0):.4f}",
                "Hypothetical cost units",
            ),
            (
                "Automated Coverage",
                f"{rec.get('automated_coverage', 0):.1%}",
                f"Review: {rec.get('human_review_rate', 0):.1%}",
            ),
            (
                "Auto Accuracy",
                f"{rec.get('auto_decision_accuracy', 0):.1%}",
                f"False approval: {rec.get('false_approval_rate', 0):.1%}",
            ),
        ]
    )

    grid_csv = get_project_root() / "reports" / "cost_optimization_report.csv"
    if grid_csv.is_file():
        grid_df = pd.read_csv(grid_csv)
        fig = px.scatter(
            grid_df,
            x="automated_coverage",
            y="expected_decision_cost",
            color="meets_capacity_constraint",
            hover_data=[
                "policy_name",
                "reject_threshold",
                "approve_threshold",
                "human_review_rate",
                "auto_decision_accuracy",
            ],
            title="Expected Decision Cost vs. Automated Coverage (82 Validation Candidates)",
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Review-Capacity Sensitivity")
    cap_df = pd.DataFrame(cost_rep.get("capacity_sensitivity", []))
    if not cap_df.empty:
        st.dataframe(cap_df, use_container_width=True)


def render_shap_explainability(metrics_payload: dict[str, Any]) -> None:
    """Section 9: Global, local, and multi-model SHAP feature attributions."""
    st.title("SHAP Explainability")
    shap_rep = metrics_payload.get("reports", {}).get("shap", {})
    if not shap_rep:
        st.info("SHAP report not found. Run `python scripts/run_explainability_and_fairness.py`.")
        return

    st.warning(shap_rep.get("disclaimer", ""))
    st.markdown(
        f"**Primary Model:** `{shap_rep.get('primary_model')}` ({shap_rep.get('explainer_type')}) | "
        f"**Compared Models:** `{', '.join(shap_rep.get('models_compared', []))}`"
    )

    top_df = pd.DataFrame(shap_rep.get("top_15_global_features", []))
    if not top_df.empty:
        fig_bar = px.bar(
            top_df.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Top 15 Global Feature Importances (Mean |SHAP|)",
        )
        fig_bar.update_layout(template="plotly_white")
        st.plotly_chart(fig_bar, use_container_width=True)

    shap_csv = get_project_root() / "reports" / "shap_global_importance.csv"
    if shap_csv.is_file():
        all_shap = pd.read_csv(shap_csv)
        top_feats = top_df.head(10)["feature"].tolist() if not top_df.empty else []
        sub = all_shap[all_shap["feature"].isin(top_feats)]
        if not sub.empty:
            fig_cmp = px.bar(
                sub,
                x="normalized_importance",
                y="feature",
                color="model_name",
                barmode="group",
                orientation="h",
                title="Cross-Model Normalized SHAP Comparison (Top 10 Features)",
            )
            fig_cmp.update_layout(template="plotly_white")
            st.plotly_chart(fig_cmp, use_container_width=True)

    local_ex = shap_rep.get("local_example", {})
    if local_ex:
        st.subheader(
            f"Illustrative Boundary Explanation (Validation Row #{local_ex.get('validation_row_index')}, "
            f"P(good)={local_ex.get('predicted_prob_good', 0):.4f})"
        )
        loc_df = pd.DataFrame(local_ex.get("top_contributions", []))
        if not loc_df.empty:
            st.dataframe(loc_df, use_container_width=True)


def render_fairness_diagnostics(metrics_payload: dict[str, Any]) -> None:
    """Section 10: Fairlearn subgroup disparities, calibration, and review rates."""
    st.title("Fairness & Subgroup Diagnostics")
    fair = metrics_payload.get("reports", {}).get("fairness", {})
    if not fair:
        st.info(
            "Fairness report not found. Run `python scripts/run_explainability_and_fairness.py`."
        )
        return

    st.warning(fair.get("disclaimer", ""))
    st.subheader("Fairlearn Disparity Summary (Validation Split)")
    disp_df = pd.DataFrame(fair.get("attribute_disparities", []))
    st.dataframe(disp_df, use_container_width=True)

    sub_df = pd.DataFrame(fair.get("subgroup_metrics", []))
    if not sub_df.empty:
        sub_df["subgroup_label"] = sub_df.apply(
            lambda r: (
                f"{r['attribute']}: {r['group']} (n={int(r['sample_size'])})"
                + (" [LOW N]" if r["low_sample_warning"] else "")
            ),
            axis=1,
        )
        melted = sub_df.melt(
            id_vars=["subgroup_label", "low_sample_warning"],
            value_vars=[
                "selection_rate",
                "false_positive_rate",
                "false_negative_rate",
                "human_review_rate",
            ],
            var_name="metric",
            value_name="rate",
        )
        fig = px.bar(
            melted,
            x="rate",
            y="subgroup_label",
            color="metric",
            barmode="group",
            orientation="h",
            title="Subgroup Rates & Human-Review Routing",
        )
        fig.update_layout(template="plotly_white", height=550)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detailed Subgroup Calibration & Accuracy")
        st.dataframe(sub_df, use_container_width=True)

    for lim in fair.get("limitations", []):
        st.markdown(f"- {lim}")


def render_data_quality(metrics_payload: dict[str, Any]) -> None:
    """Section 12: Data validation, missing/duplicate checks, and provenance."""
    st.title("Data Quality & Provenance")
    dq = metrics_payload.get("reports", {}).get("data_quality", {})
    if not dq:
        st.info("Data quality report not found. Run `python scripts/validate_data.py`.")
        return

    render_kpi_row(
        [
            (
                "Validation Status",
                "PASSED" if dq.get("is_valid") else "FAILED",
                "Schema & domain rules",
            ),
            ("Missing Values", str(dq.get("missing_values_total", 0)), "Across 21 raw columns"),
            (
                "Exact Duplicates",
                str(dq.get("duplicate_rows_count", 0)),
                f"Feature-only dups: {dq.get('duplicate_feature_rows_count', 0)}",
            ),
            (
                "Dataset Size",
                f"{dq.get('n_rows', 0)} x {dq.get('n_columns', 0)}",
                "Raw SHA-256 verified",
            ),
        ]
    )

    st.markdown(f"**Raw File SHA-256:** `{dq.get('raw_file_sha256')}`")
    num_sum = pd.DataFrame(dq.get("numerical_summary", {})).T
    if not num_sum.empty:
        num_sum["iqr_outliers"] = pd.Series(dq.get("iqr_outlier_counts", {}))
        num_sum["invalid_count"] = pd.Series(dq.get("invalid_numerical_counts", {}))
        st.subheader("Numerical Summary & Outliers")
        st.dataframe(num_sum, use_container_width=True)

    st.subheader("Validation Issues & Informational Notes")
    issues_df = pd.DataFrame(dq.get("issues", []))
    if not issues_df.empty:
        st.dataframe(issues_df[["severity", "column", "message"]], use_container_width=True)


def render_drift_monitoring() -> None:
    """Section 13: Offline batch drift monitoring status and real Evidently outputs."""
    st.title("Offline Batch Drift Monitoring")
    st.caption(
        "Batch monitoring compares reference data against incoming offline batches using Evidently. "
        "No live streaming telemetry or fabricated drift scores are displayed."
    )

    drift_json_path = get_project_root() / "reports" / "monitoring" / "drift_report.json"
    if not drift_json_path.is_file():
        st.info(
            "No offline batch drift monitoring report has been generated yet. "
            "Run the Phase 14 drift monitoring workflow (`scripts/run_monitoring.py`) "
            "to populate feature drift, prediction drift, and batch quality metrics."
        )
        return

    drift_data = json.loads(drift_json_path.read_text(encoding="utf-8"))
    render_kpi_row(
        [
            ("Reference Rows", str(drift_data.get("reference_rows", "N/A")), "Training baseline"),
            (
                "Current Batch Rows",
                str(drift_data.get("current_rows", "N/A")),
                drift_data.get("batch_name", "Batch"),
            ),
            (
                "Dataset Drift Detected",
                str(drift_data.get("dataset_drift_detected", "N/A")),
                f"Drifted features: {drift_data.get('n_drifted_features', 'N/A')}",
            ),
            (
                "Prediction Drift Score",
                str(drift_data.get("prediction_drift_score", "N/A")),
                "Offline batch comparison",
            ),
        ]
    )
    if drift_data.get("feature_drift"):
        fd_df = pd.DataFrame(drift_data["feature_drift"])
        fig_fd = px.bar(
            fd_df.sort_values("score", ascending=True),
            x="score",
            y="column",
            color="drift_detected",
            orientation="h",
            hover_data=["method", "threshold"],
            title="Evidently Per-Feature Drift Scores / p-values",
        )
        fig_fd.update_layout(template="plotly_white", height=520)
        st.plotly_chart(fig_fd, use_container_width=True)
        st.dataframe(fd_df, use_container_width=True)

    labeled_perf = drift_data.get("labeled_performance")
    if labeled_perf:
        st.subheader("Batch Labeled Performance Monitoring")
        st.json(labeled_perf)

    drift_html = get_project_root() / "reports" / "monitoring" / "evidently_drift_report.html"
    if drift_html.is_file():
        st.markdown(f"Evidently HTML report saved at: `{drift_html}`")


def render_model_information(
    model_info: dict[str, Any],
    metrics_payload: dict[str, Any],
) -> None:
    """Section 14: Model Card metadata, hyperparameters, features, and limitations."""
    st.title("Model Information & Model Card")
    card = metrics_payload.get("reports", {}).get("model_card", {})

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Active Serving Metadata (`/model-info`)")
        st.json(
            {
                "project_name": model_info.get("project_name"),
                "model_version": model_info.get("model_version"),
                "model_name": model_info.get("model_name"),
                "calibration_method": model_info.get("calibration_method"),
                "random_seed": model_info.get("random_seed"),
                "hyperparameters": model_info.get("hyperparameters"),
                "default_thresholds": model_info.get("default_thresholds"),
            }
        )
    with col2:
        st.subheader("Raw Input Schema (20 Features)")
        st.write(model_info.get("raw_features", []))

    if card:
        st.subheader("Known Limitations & Responsible-Use Constraints")
        for lim in card.get("known_limitations", []):
            st.markdown(f"- {lim}")
