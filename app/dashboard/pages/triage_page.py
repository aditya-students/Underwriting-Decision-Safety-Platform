"""Section 11: Interactive Applicant Triage Demo powered by FastAPI /predict and /explain."""

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from app.dashboard.api_client import ApiClientError, UnderwritingApiClient
from app.dashboard.components.ui import (
    render_decision_badge,
    render_kpi_row,
    render_safety_banner,
)
from underwriting.data.schema import CATEGORICAL_FEATURES

PRESET_APPLICANTS: dict[str, dict[str, Any]] = {
    "Low-Risk Profile (Simulated)": {
        "checking_account_status": "A14",
        "duration_months": 12,
        "credit_history": "A34",
        "purpose": "A43",
        "credit_amount": 1500,
        "savings_account": "A64",
        "employment_duration": "A75",
        "installment_rate_pct": 2,
        "personal_status_sex": "A93",
        "other_debtors_guarantors": "A101",
        "present_residence_since": 4,
        "property": "A121",
        "age_years": 42,
        "other_installment_plans": "A143",
        "housing": "A152",
        "existing_credits_count": 1,
        "job": "A173",
        "dependents_count": 1,
        "telephone": "A192",
        "foreign_worker": "A201",
    },
    "Uncertain / Review-Band Profile (Simulated)": {
        "checking_account_status": "A12",
        "duration_months": 24,
        "credit_history": "A32",
        "purpose": "A43",
        "credit_amount": 2500,
        "savings_account": "A61",
        "employment_duration": "A73",
        "installment_rate_pct": 3,
        "personal_status_sex": "A93",
        "other_debtors_guarantors": "A101",
        "present_residence_since": 2,
        "property": "A121",
        "age_years": 34,
        "other_installment_plans": "A143",
        "housing": "A152",
        "existing_credits_count": 1,
        "job": "A173",
        "dependents_count": 1,
        "telephone": "A192",
        "foreign_worker": "A201",
    },
    "Higher-Risk Profile (Simulated)": {
        "checking_account_status": "A11",
        "duration_months": 48,
        "credit_history": "A30",
        "purpose": "A40",
        "credit_amount": 9500,
        "savings_account": "A61",
        "employment_duration": "A71",
        "installment_rate_pct": 4,
        "personal_status_sex": "A92",
        "other_debtors_guarantors": "A101",
        "present_residence_since": 1,
        "property": "A124",
        "age_years": 22,
        "other_installment_plans": "A141",
        "housing": "A151",
        "existing_credits_count": 1,
        "job": "A172",
        "dependents_count": 1,
        "telephone": "A191",
        "foreign_worker": "A201",
    },
}


def _cat_select(col_name: str, default_code: str) -> str:
    """Render a selectbox displaying human-readable labels mapped back to UCI codes."""
    spec = CATEGORICAL_FEATURES[col_name]
    codes = list(spec.allowed_codes.keys())
    default_idx = codes.index(default_code) if default_code in codes else 0
    return str(
        st.selectbox(
            spec.description,
            options=codes,
            index=default_idx,
            format_func=lambda code: f"{code} — {spec.allowed_codes[code]}",
            key=f"triage_{col_name}",
        )
    )


def render_applicant_triage_demo(
    client: UnderwritingApiClient,
    model_info: dict[str, Any],
) -> None:
    """Section 11: Interactive Applicant Triage Demo calling FastAPI /predict and /explain."""
    st.title("Applicant Triage Demo (Simulated Decision Support)")
    render_safety_banner(
        "All recommendations below are <strong>simulated educational outputs</strong> via FastAPI HTTP calls, "
        "not real credit decisions or legal adverse-action notices."
    )

    preset_name = st.selectbox(
        "Load Illustrative Synthetic Profile", list(PRESET_APPLICANTS.keys())
    )
    defaults = PRESET_APPLICANTS[preset_name]

    available_policies = list(
        model_info.get("available_policies", {"recommended_cost_optimal": {}}).keys()
    )
    selected_policy = st.selectbox("Abstention Policy", available_policies, index=0)

    with st.form("applicant_triage_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            checking = _cat_select(
                "checking_account_status", str(defaults["checking_account_status"])
            )
            duration = int(
                st.number_input(
                    "Duration (Months)",
                    min_value=1,
                    max_value=120,
                    value=int(defaults["duration_months"]),
                )
            )
            history = _cat_select("credit_history", str(defaults["credit_history"]))
            purpose = _cat_select("purpose", str(defaults["purpose"]))
            amount = float(
                st.number_input(
                    "Credit Amount (DM)",
                    min_value=1.0,
                    max_value=1_000_000.0,
                    value=float(defaults["credit_amount"]),
                    step=100.0,
                )
            )
            savings = _cat_select("savings_account", str(defaults["savings_account"]))
            employment = _cat_select("employment_duration", str(defaults["employment_duration"]))
        with col2:
            inst_rate = int(
                st.slider(
                    "Installment Rate Tier (1-4)",
                    min_value=1,
                    max_value=4,
                    value=int(defaults["installment_rate_pct"]),
                )
            )
            personal_sex = _cat_select("personal_status_sex", str(defaults["personal_status_sex"]))
            debtors = _cat_select(
                "other_debtors_guarantors", str(defaults["other_debtors_guarantors"])
            )
            residence = int(
                st.slider(
                    "Present Residence Since (1-4)",
                    min_value=1,
                    max_value=4,
                    value=int(defaults["present_residence_since"]),
                )
            )
            prop = _cat_select("property", str(defaults["property"]))
            age = int(
                st.number_input(
                    "Age (Years)", min_value=18, max_value=120, value=int(defaults["age_years"])
                )
            )
            other_plans = _cat_select(
                "other_installment_plans", str(defaults["other_installment_plans"])
            )
        with col3:
            housing = _cat_select("housing", str(defaults["housing"]))
            existing_credits = int(
                st.number_input(
                    "Existing Credits at Bank",
                    min_value=1,
                    max_value=50,
                    value=int(defaults["existing_credits_count"]),
                )
            )
            job = _cat_select("job", str(defaults["job"]))
            dependents = int(
                st.number_input(
                    "Dependents Count",
                    min_value=1,
                    max_value=20,
                    value=int(defaults["dependents_count"]),
                )
            )
            telephone = _cat_select("telephone", str(defaults["telephone"]))
            foreign = _cat_select("foreign_worker", str(defaults["foreign_worker"]))

        submitted = st.form_submit_button("Evaluate & Explain (Simulated)", type="primary")

    if not submitted:
        st.info(
            "Adjust features or select a profile, then click **Evaluate & Explain (Simulated)**."
        )
        return

    applicant_payload = {
        "checking_account_status": checking,
        "duration_months": duration,
        "credit_history": history,
        "purpose": purpose,
        "credit_amount": amount,
        "savings_account": savings,
        "employment_duration": employment,
        "installment_rate_pct": inst_rate,
        "personal_status_sex": personal_sex,
        "other_debtors_guarantors": debtors,
        "present_residence_since": residence,
        "property": prop,
        "age_years": age,
        "other_installment_plans": other_plans,
        "housing": housing,
        "existing_credits_count": existing_credits,
        "job": job,
        "dependents_count": dependents,
        "telephone": telephone,
        "foreign_worker": foreign,
    }
    policy_override = {"policy_name": selected_policy}

    with st.spinner("Calling FastAPI /predict and /explain..."):
        try:
            pred = client.predict(applicant_payload, policy=policy_override)
            exp = client.explain(applicant_payload, top_k=10, policy=policy_override)
        except ApiClientError as exc:
            st.error(str(exc))
            return

    st.subheader("Simulated Decision-Support Output")
    render_decision_badge(str(pred["decision"]))
    st.caption(pred.get("disclaimer", ""))

    render_kpi_row(
        [
            ("Calibrated P(good)", f"{pred['prob_good']:.2%}", f"P(bad) = {pred['prob_bad']:.2%}"),
            ("Confidence", f"{pred['confidence']:.2%}", "Not a guarantee of correctness"),
            (
                "Human Review Required",
                "Yes" if pred["human_review_required"] else "No",
                f"Policy: {pred['thresholds_used']['policy_name']}",
            ),
            (
                "Boundary Margin",
                f"{pred['decision_boundary_margin']:+.3f}",
                f"Entropy: {pred['predictive_entropy_bits']:.3f} bits",
            ),
        ]
    )

    st.subheader("Local SHAP Feature Contributions")
    st.caption(exp.get("disclaimer", ""))
    contrib_df = pd.DataFrame(exp.get("top_contributions", [])).iloc[::-1]
    if not contrib_df.empty:
        contrib_df["direction"] = contrib_df["shap_value"].apply(
            lambda v: "Toward Good (+)" if v > 0 else "Toward Bad (-)"
        )
        fig = px.bar(
            contrib_df,
            x="shap_value",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={"Toward Good (+)": "#059669", "Toward Bad (-)": "#dc2626"},
            hover_data=["transformed_value"],
            title=f"Top 10 Local SHAP Attributions ({exp.get('explainer_type')})",
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
