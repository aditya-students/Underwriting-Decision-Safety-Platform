"""Fairlearn subgroup diagnostics and calibration disparity checks."""

from underwriting.fairness.diagnostics import (
    FAIRNESS_DISCLAIMER,
    evaluate_attribute_fairness,
    prepare_sensitive_attributes,
    run_fairness_diagnostics,
)

__all__ = [
    "FAIRNESS_DISCLAIMER",
    "evaluate_attribute_fairness",
    "prepare_sensitive_attributes",
    "run_fairness_diagnostics",
]
