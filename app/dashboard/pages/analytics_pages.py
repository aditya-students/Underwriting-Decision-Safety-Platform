"""Analytics dashboard sections: Overview, Dataset, Models, Calibration, Coverage."""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.dashboard.components.ui import (
    COLOR_APPROVE,
    COLOR_PRIMARY,
    COLOR_REJECT,
    COLOR_REVIEW,
    render_kpi_row,
    render_safety_banner,
)
from underwriting.utils.config import get_project_root


def render_overview(
    model_info: dict[str, Any],
    metrics_payload: dict[str, Any],
) -> None:
    """Section 1: Executive overview of decision-safety KPIs and workflow."""
    st.title("Underwriting Decision Safety Platform")
    render_safety_banner()
    st.markdown(
        "This platform investigates whether a credit-risk classifier can emit "
        "**well-calibrated probabilities** and **defer uncertain cases to human review** "
        "under asymmetric decision costs."
    )

    reports = metrics_payload.get("reports", {})
    test_eval = reports.get("final_test_evaluation", {})
    test_cls = test_eval.get("test_classification_metrics", {})
    locked_pol = test_eval.get("locked_recommended_policy_test_results", {})
    default_t = model_info.get("default_thresholds", {})

    render_kpi_row(
        [
            (
                "Selected Model",
                f"{model_info.get('model_name', 'N/A')}",
                f"Calibration: {model_info.get('calibration_method', 'N/A')} | v{model_info.get('model_version', 'N/A')}",
            ),
            (
                "Test ROC-AUC",
                f"{test_cls.get('roc_auc', 0):.4f}" if test_cls else "N/A",
                f"PR-AUC: {test_cls.get('pr_auc', 0):.4f}" if test_cls else "Held-out test split",
            ),
            (
                "Test Brier / ECE",
                f"{test_cls.get('brier_score', 0):.4f} / {test_cls.get('ece', 0):.4f}"
                if test_cls
                else "N/A",
                "Lower indicates better probability quality",
            ),
            (
                "Locked Auto Accuracy",
                f"{locked_pol.get('auto_decision_accuracy', 0):.1%}"
                if locked_pol.get("auto_decision_accuracy") is not None
                else "N/A",
                f"Coverage: {locked_pol.get('overall_coverage', 0):.1%} | Review: {locked_pol.get('human_review_rate', 0):.1%}",
            ),
        ]
    )

    st.subheader("Three-Way Decision Routing Policy")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.success(
            f"**APPROVE_RECOMMENDATION**\n\n"
            f"`P(good) >= {default_t.get('approve_threshold', 0.80):.2f}`\n\n"
            "High-confidence positive credit-risk simulation."
        )
    with col2:
        st.warning(
            f"**HUMAN_REVIEW**\n\n"
            f"`{default_t.get('reject_threshold', 0.45):.2f} < P(good) < "
            f"{default_t.get('approve_threshold', 0.80):.2f}`\n\n"
            "Uncertain band deferred for manual underwriting assessment."
        )
    with col3:
        st.error(
            f"**REJECT_RECOMMENDATION**\n\n"
            f"`P(good) <= {default_t.get('reject_threshold', 0.45):.2f}`\n\n"
            "High-confidence negative credit-risk simulation."
        )


def render_dataset_explorer(metrics_payload: dict[str, Any]) -> None:
    """Section 2: Interactive exploration of the processed German Credit dataset."""
    st.title("Dataset Explorer")
    render_safety_banner()

    eda = metrics_payload.get("reports", {}).get("eda_summary", {})
    if not eda:
        st.info("EDA summary report not found. Run `python scripts/run_eda.py`.")
        return

    counts = eda.get("target_counts", {})
    render_kpi_row(
        [
            ("Total Instances", str(eda.get("n_rows", "N/A")), "UCI German Credit benchmark"),
            ("Total Columns", str(eda.get("n_columns", "N/A")), "20 features + target"),
            ("Good Credit (1)", str(counts.get("good", "N/A")), "70.0% historical class"),
            (
                "Bad Credit (2)",
                str(counts.get("bad", "N/A")),
                f"Imbalance {eda.get('imbalance_ratio_good_to_bad', 'N/A')}:1",
            ),
        ]
    )

    processed_path = get_project_root() / "data" / "processed" / "german_credit_clean.parquet"
    if processed_path.is_file():
        df = pd.read_parquet(processed_path)
        col_left, col_right = st.columns(2)
        with col_left:
            num_feature = st.selectbox(
                "Inspect Numerical Feature Distribution",
                [
                    "credit_amount",
                    "duration_months",
                    "age_years",
                    "installment_rate_pct",
                    "present_residence_since",
                    "existing_credits_count",
                    "dependents_count",
                ],
            )
            fig_hist = px.histogram(
                df,
                x=num_feature,
                color="credit_risk",
                barmode="overlay",
                color_discrete_map={"good": COLOR_PRIMARY, "bad": COLOR_REJECT},
                title=f"{num_feature} by Credit Risk",
            )
            fig_hist.update_layout(template="plotly_white")
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_right:
            assoc_df = pd.DataFrame(
                [
                    {
                        "feature": item["feature"],
                        "cramers_v": item["cramers_v"],
                        "chi2_p_value": item["chi2_p_value"],
                    }
                    for item in eda.get("categorical_target_associations", [])
                ]
            ).sort_values("cramers_v", ascending=True)
            fig_assoc = px.bar(
                assoc_df,
                x="cramers_v",
                y="feature",
                orientation="h",
                hover_data=["chi2_p_value"],
                title="Categorical Association with Credit Risk (Cramér's V)",
                color="cramers_v",
                color_continuous_scale="Blues",
            )
            fig_assoc.update_layout(template="plotly_white")
            st.plotly_chart(fig_assoc, use_container_width=True)

        with st.expander("Sample Processed Records (First 25 Rows)"):
            st.dataframe(df.head(25), use_container_width=True)


def render_model_comparison(metrics_payload: dict[str, Any]) -> None:
    """Section 3: Baseline vs Tuned model comparison on validation split."""
    st.title("Model Comparison (Validation Split)")
    st.caption(
        "Models were trained via 5-fold stratified CV on X_train and compared strictly on X_val."
    )

    reports = metrics_payload.get("reports", {})
    baseline_models = reports.get("model_comparison_baseline", {}).get("models", [])
    tuned_models = reports.get("model_comparison_tuned", {}).get("models", [])

    if not tuned_models:
        st.info("Tuned model comparison report not found. Run `python scripts/tune_models.py`.")
        return

    tuned_df = pd.DataFrame(tuned_models)
    selected = reports.get("model_comparison_tuned", {}).get("selected_model", {})
    st.info(
        f"**Selected Validation Model:** `{selected.get('model_name')}` | "
        f"Best Params: `{selected.get('best_params')}`"
    )

    metric_cols = ["val_roc_auc", "val_pr_auc", "val_f1_score", "val_brier_score"]
    melted = tuned_df.melt(
        id_vars=["model_name"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="score",
    )
    melted["metric"] = melted["metric"].str.replace("val_", "", regex=False)
    fig = px.bar(
        melted,
        x="model_name",
        y="score",
        color="metric",
        barmode="group",
        title="Tuned Candidate Models — Validation Metrics",
    )
    fig.update_layout(template="plotly_white", yaxis_range=[0, 1.0])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tuned Model Metrics Table")
    display_cols = [
        c
        for c in (
            "model_name",
            "cv_best_roc_auc",
            "val_roc_auc",
            "val_pr_auc",
            "val_f1_score",
            "val_brier_score",
            "val_log_loss",
            "delta_val_roc_auc",
            "fit_time_seconds",
        )
        if c in tuned_df.columns
    ]
    st.dataframe(tuned_df[display_cols], use_container_width=True)

    if baseline_models:
        with st.expander("Phase 5 Untuned Baseline Comparison"):
            base_df = pd.DataFrame(baseline_models)
            st.dataframe(
                base_df[
                    [
                        "model_name",
                        "cv_roc_auc_mean",
                        "val_roc_auc",
                        "val_pr_auc",
                        "val_brier_score",
                        "fit_time_seconds",
                    ]
                ],
                use_container_width=True,
            )


def render_model_performance(metrics_payload: dict[str, Any]) -> None:
    """Section 4: Validation vs Locked Held-Out Test Performance & Confusion Matrix."""
    st.title("Model Performance (Validation vs. Held-Out Test)")
    reports = metrics_payload.get("reports", {})
    tuned_selected = reports.get("model_comparison_tuned", {}).get("selected_model", {})
    val_m = tuned_selected.get("validation_metrics", {})
    test_eval = reports.get("final_test_evaluation", {})
    test_m = test_eval.get("test_classification_metrics", {})

    if not test_m:
        st.info("Locked test evaluation not found. Run `python scripts/evaluate.py`.")
        return

    render_kpi_row(
        [
            (
                "Test ROC-AUC",
                f"{test_m.get('roc_auc', 0):.4f}",
                f"Val: {val_m.get('roc_auc', 0):.4f}",
            ),
            ("Test PR-AUC", f"{test_m.get('pr_auc', 0):.4f}", f"Val: {val_m.get('pr_auc', 0):.4f}"),
            (
                "Test Accuracy",
                f"{test_m.get('accuracy', 0):.4f}",
                f"Val: {val_m.get('accuracy', 0):.4f}",
            ),
            (
                "Test F1-Score",
                f"{test_m.get('f1_score', 0):.4f}",
                f"Val: {val_m.get('f1_score', 0):.4f}",
            ),
        ]
    )

    col_l, col_r = st.columns(2)
    with col_l:
        cm = [
            [int(test_m.get("tn", 0)), int(test_m.get("fp", 0))],
            [int(test_m.get("fn", 0)), int(test_m.get("tp", 0))],
        ]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Bad (0)", "Predicted Good (1)"],
            y=["Actual Bad (0)", "Actual Good (1)"],
            color_continuous_scale="Blues",
            title="Held-Out Test Confusion Matrix (threshold = 0.50)",
        )
        fig_cm.update_layout(template="plotly_white")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_r:
        comp_rows = [
            {"metric": m, "Validation": val_m.get(m), "Held-Out Test": test_m.get(m)}
            for m in (
                "roc_auc",
                "pr_auc",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "brier_score",
            )
        ]
        comp_df = pd.DataFrame(comp_rows).melt(
            id_vars=["metric"], var_name="split", value_name="score"
        )
        fig_bar = px.bar(
            comp_df,
            x="metric",
            y="score",
            color="split",
            barmode="group",
            title="Validation vs. Locked Held-Out Test Comparison",
        )
        fig_bar.update_layout(template="plotly_white", yaxis_range=[0, 1.0])
        st.plotly_chart(fig_bar, use_container_width=True)


def render_probability_calibration(metrics_payload: dict[str, Any]) -> None:
    """Section 5: Calibration comparison, reliability diagram, and ECE sensitivity."""
    st.title("Probability Calibration & Reliability")
    cal = metrics_payload.get("reports", {}).get("calibration", {})
    if not cal:
        st.info("Calibration report not found. Run `python scripts/calibrate_models.py`.")
        return

    results_df = pd.DataFrame(cal.get("results", []))
    st.markdown(
        f"**Selected Calibration:** `{cal.get('selected_calibration_method')}` "
        "(fitted strictly on `X_train` via 5-fold `CalibratedClassifierCV`, evaluated on `X_val`)."
    )
    st.dataframe(
        results_df[
            ["method", "val_brier_score", "val_log_loss", "val_ece", "val_mce", "val_roc_auc"]
        ],
        use_container_width=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        bins_dict = cal.get("calibration_bins", {})
        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line={"dash": "dash", "color": "gray"},
            )
        )
        for method, bin_rows in bins_dict.items():
            bdf = pd.DataFrame(bin_rows).dropna(
                subset=["mean_predicted_prob", "observed_positive_freq"]
            )
            fig_rel.add_trace(
                go.Scatter(
                    x=bdf["mean_predicted_prob"],
                    y=bdf["observed_positive_freq"],
                    mode="lines+markers",
                    name=method,
                    text=[f"n={int(c)}" for c in bdf["count"]],
                )
            )
        fig_rel.update_layout(
            title="Reliability Diagram (Validation Split)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Positive Frequency",
            template="plotly_white",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1],
        )
        st.plotly_chart(fig_rel, use_container_width=True)

    with col_r:
        sens_df = pd.DataFrame(cal.get("ece_binning_sensitivity", []))
        if not sens_df.empty:
            fig_sens = px.line(
                sens_df,
                x="n_bins_requested",
                y="ece",
                color="strategy",
                markers=True,
                title="ECE Binning Sensitivity (Bin Count & Strategy)",
                labels={"n_bins_requested": "Requested Bins", "ece": "ECE"},
            )
            fig_sens.update_layout(template="plotly_white")
            st.plotly_chart(fig_sens, use_container_width=True)

    st.subheader("ECE Limitations")
    for lim in cal.get("ece_limitations", []):
        st.markdown(f"- {lim}")


def render_coverage_vs_quality(metrics_payload: dict[str, Any]) -> None:
    """Section 6: Selective-classification coverage-vs-quality trade-off analysis."""
    st.title("Coverage vs. Quality (Abstention Engine)")
    abst = metrics_payload.get("reports", {}).get("abstention", {})
    if not abst:
        st.info("Abstention report not found. Run `python scripts/evaluate_abstention.py`.")
        return

    st.caption(abst.get("disclaimer", ""))
    policies_df = pd.DataFrame(abst.get("policies", []))
    curve_df = pd.DataFrame(abst.get("coverage_quality_curve", []))

    fig = go.Figure()
    valid_curve = curve_df.dropna(subset=["auto_decision_accuracy", "error_rate"])
    fig.add_trace(
        go.Scatter(
            x=valid_curve["overall_coverage"],
            y=valid_curve["auto_decision_accuracy"],
            mode="lines+markers",
            name="Auto-Decision Accuracy",
            line={"color": COLOR_APPROVE},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid_curve["overall_coverage"],
            y=valid_curve["error_rate"],
            mode="lines+markers",
            name="Automated Error Rate",
            line={"color": COLOR_REJECT},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid_curve["overall_coverage"],
            y=valid_curve["false_approval_rate"],
            mode="lines+markers",
            name="False Approval Rate",
            line={"color": COLOR_REVIEW, "dash": "dot"},
        )
    )
    fig.update_layout(
        title="Coverage vs. Auto-Decision Quality Curve (Validation Split)",
        xaxis_title="Overall Automated Coverage",
        yaxis_title="Rate",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Preset Abstention Policies (Validation Split)")
    st.dataframe(
        policies_df[
            [
                "policy_name",
                "reject_threshold",
                "approve_threshold",
                "overall_coverage",
                "human_review_rate",
                "auto_decision_accuracy",
                "auto_decision_precision",
                "auto_decision_recall",
                "error_rate",
                "false_approval_rate",
                "false_rejection_rate",
            ]
        ],
        use_container_width=True,
    )
