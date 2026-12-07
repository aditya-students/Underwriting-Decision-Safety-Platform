"""Main Streamlit application for the Underwriting Decision Safety Platform."""

import os
import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.dashboard.api_client import ApiClientError, UnderwritingApiClient  # noqa: E402
from app.dashboard.components.ui import inject_dashboard_styles  # noqa: E402
from app.dashboard.pages.analytics_pages import (  # noqa: E402
    render_coverage_vs_quality,
    render_dataset_explorer,
    render_model_comparison,
    render_model_performance,
    render_overview,
    render_probability_calibration,
)
from app.dashboard.pages.safety_and_ops_pages import (  # noqa: E402
    render_cost_optimization,
    render_data_quality,
    render_decision_policy_simulator,
    render_drift_monitoring,
    render_fairness_diagnostics,
    render_model_information,
    render_shap_explainability,
)
from app.dashboard.pages.triage_page import render_applicant_triage_demo  # noqa: E402

NAVIGATION_SECTIONS = [
    "Overview",
    "Dataset Explorer",
    "Model Comparison",
    "Model Performance",
    "Probability Calibration",
    "Coverage vs Quality",
    "Decision Policy Simulator",
    "Cost Optimization",
    "SHAP Explainability",
    "Fairness Diagnostics",
    "Applicant Triage Demo",
    "Data Quality",
    "Drift Monitoring",
    "Model Information",
]


def main() -> None:
    """Render sidebar navigation and dispatch to the selected dashboard section."""
    st.set_page_config(
        page_title="Underwriting Decision Safety Platform",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dashboard_styles()

    api_url = os.getenv("API_BASE_URL", "http://localhost:8000")
    client = UnderwritingApiClient(base_url=api_url)

    with st.sidebar:
        st.markdown("## Underwriting Safety")
        st.caption("Educational Decision-Support Dashboard")
        selected_section = st.radio("Navigation", NAVIGATION_SECTIONS)
        st.divider()
        st.caption(f"Backend URL: `{api_url}`")

    try:
        with st.spinner("Connecting to FastAPI backend..."):
            health = client.get_health()
            model_info = client.get_model_info()
            metrics_payload = client.get_metrics()
        with st.sidebar:
            st.success(
                f"API {health.get('status', 'healthy').upper()} | "
                f"Model `{health.get('model_name')}` v{health.get('model_version')}"
            )
    except ApiClientError as exc:
        with st.sidebar:
            st.error("API Disconnected")
        st.error(
            f"Cannot connect to the FastAPI backend (`{api_url}`). "
            "Start the API server with: `uvicorn app.api.main:app --port 8000`.\n\n"
            f"Details: {exc}"
        )
        return

    if selected_section == "Overview":
        render_overview(model_info, metrics_payload)
    elif selected_section == "Dataset Explorer":
        render_dataset_explorer(metrics_payload)
    elif selected_section == "Model Comparison":
        render_model_comparison(metrics_payload)
    elif selected_section == "Model Performance":
        render_model_performance(metrics_payload)
    elif selected_section == "Probability Calibration":
        render_probability_calibration(metrics_payload)
    elif selected_section == "Coverage vs Quality":
        render_coverage_vs_quality(metrics_payload)
    elif selected_section == "Decision Policy Simulator":
        render_decision_policy_simulator(client, model_info)
    elif selected_section == "Cost Optimization":
        render_cost_optimization(metrics_payload)
    elif selected_section == "SHAP Explainability":
        render_shap_explainability(metrics_payload)
    elif selected_section == "Fairness Diagnostics":
        render_fairness_diagnostics(metrics_payload)
    elif selected_section == "Applicant Triage Demo":
        render_applicant_triage_demo(client, model_info)
    elif selected_section == "Data Quality":
        render_data_quality(metrics_payload)
    elif selected_section == "Drift Monitoring":
        render_drift_monitoring()
    elif selected_section == "Model Information":
        render_model_information(model_info, metrics_payload)


if __name__ == "__main__":
    main()
