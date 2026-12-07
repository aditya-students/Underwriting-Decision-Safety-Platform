"""Tests for Phase 10 Fairlearn subgroup diagnostics and calibration disparity checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from underwriting.decision.abstention import AbstentionPolicy
from underwriting.fairness.diagnostics import (
    FAIRNESS_DISCLAIMER,
    evaluate_attribute_fairness,
    prepare_sensitive_attributes,
    run_fairness_diagnostics,
)


def test_evaluate_attribute_fairness_exact_disparities_and_small_sample_warning() -> None:
    """Verify Fairlearn disparity metrics, group calibration, and min_subgroup_size flags."""
    policy = AbstentionPolicy(name="balanced", approve_threshold=0.80, reject_threshold=0.30)
    # Group A (n=4 >= 4): preds [1, 1, 0, 0] -> selection_rate = 0.50; auto_acc = 1.0
    # Group B (n=2 < 4): preds [0, 0] -> selection_rate = 0.00; low_sample_warning = True
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.90, 0.85, 0.20, 0.15, 0.45, 0.10])
    sf = pd.Series(["A", "A", "A", "A", "B", "B"])

    summary, sub_df = evaluate_attribute_fairness(
        y_true=y_true,
        y_prob=y_prob,
        sensitive_series=sf,
        attribute_name="age_group",
        policy=policy,
        min_subgroup_size=4,
    )

    assert summary["demographic_parity_difference"] == pytest.approx(0.50)
    assert summary["demographic_parity_ratio"] == pytest.approx(0.0)
    assert summary["small_sample_groups"] == ["B"]
    assert "min_subgroup_size=4" in summary["uncertainty_warning"]

    row_a = sub_df[sub_df["group"] == "A"].iloc[0]
    row_b = sub_df[sub_df["group"] == "B"].iloc[0]
    assert bool(row_a["low_sample_warning"]) is False
    assert bool(row_b["low_sample_warning"]) is True
    assert row_a["human_review_rate"] == 0.0
    assert row_b["human_review_rate"] == 0.5


def test_run_fairness_diagnostics_end_to_end(tmp_path: Path) -> None:
    """Run fairness diagnostics on synthetic validation inputs and verify reports/charts."""
    x_eval = pd.DataFrame(
        {
            "personal_status_sex": ["A93"] * 4 + ["A92"] * 4,
            "age_years": [22, 23, 30, 31, 40, 42, 55, 60],
            "foreign_worker": ["A201"] * 6 + ["A202"] * 2,
        }
    )
    sensitive = prepare_sensitive_attributes(x_eval)
    assert list(sensitive.columns) == ["personal_status_sex", "age_group", "foreign_worker"]

    y_eval = np.array([1, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.85, 0.30, 0.72, 0.90, 0.25, 0.88, 0.45, 0.78])
    policy = AbstentionPolicy(name="test_pol", approve_threshold=0.80, reject_threshold=0.35)

    sub_df, payload = run_fairness_diagnostics(
        x_eval=x_eval,
        y_eval=y_eval,
        y_prob=y_prob,
        policy=policy,
        root_dir=tmp_path,
    )

    assert len(sub_df) > 0
    assert payload["disclaimer"] == FAIRNESS_DISCLAIMER
    assert payload["test_set_untouched"] is True
    assert (tmp_path / "reports" / "fairness_subgroup_metrics.csv").is_file()
    assert (tmp_path / "reports" / "fairness_report.json").is_file()
    assert (tmp_path / "reports" / "fairness_report.md").is_file()
    for fig in payload["figures"]:
        assert Path(fig).is_file()
