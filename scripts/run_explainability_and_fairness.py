"""Run Phase 10 SHAP explainability and Fairlearn subgroup fairness diagnostics."""

from underwriting.explainability.shap_explainer import run_shap_analysis
from underwriting.fairness.diagnostics import run_fairness_diagnostics
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.run_explainability_and_fairness")


def main() -> None:
    """Execute SHAP global/local/model-comparison and Fairlearn diagnostics on X_val."""
    shap_df, shap_payload = run_shap_analysis()
    fair_df, fair_payload = run_fairness_diagnostics()
    logger.info(
        "Phase 10 complete | shap_models=%s | shap_rows=%d | fairness_subgroups=%d",
        shap_payload["models_compared"],
        len(shap_df),
        len(fair_df),
    )


if __name__ == "__main__":
    main()
