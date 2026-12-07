"""SHAP global and local explainability modules."""

from underwriting.explainability.shap_explainer import (
    SHAP_DISCLAIMER,
    ShapResult,
    explain_pipeline,
    explain_single_instance,
    run_shap_analysis,
)

__all__ = [
    "SHAP_DISCLAIMER",
    "ShapResult",
    "explain_pipeline",
    "explain_single_instance",
    "run_shap_analysis",
]
