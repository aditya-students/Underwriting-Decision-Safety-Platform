"""Tests for Phase 9 cost-sensitive policy optimization and capacity constraints."""

import json
from pathlib import Path

import numpy as np
import pytest

from underwriting.decision.abstention import AbstentionPolicy
from underwriting.decision.cost_policy import (
    COST_DISCLAIMER,
    CostAssumptions,
    evaluate_policy_cost,
    optimize_cost_thresholds,
    run_cost_optimization,
)
from underwriting.utils.exceptions import DecisionPolicyError


def test_cost_assumptions_validation_errors() -> None:
    """Negative costs or out-of-range review capacity must raise DecisionPolicyError."""
    with pytest.raises(DecisionPolicyError, match="non-negative"):
        CostAssumptions(false_positive_cost=-1.0)

    with pytest.raises(DecisionPolicyError, match="max_review_rate"):
        CostAssumptions(max_review_rate=0.0)

    with pytest.raises(DecisionPolicyError, match="max_review_rate"):
        CostAssumptions(max_review_rate=1.2)


def test_evaluate_policy_cost_exact_math() -> None:
    """Verify exact FP, FN, human review, and automated decision cost calculations."""
    costs = CostAssumptions(
        false_positive_cost=5.0,
        false_negative_cost=1.0,
        human_review_cost=0.5,
        automated_decision_cost=0.05,
        max_review_rate=0.50,
    )
    policy = AbstentionPolicy(name="exact", approve_threshold=0.80, reject_threshold=0.30)
    # 5 samples:
    # 0.90 (y=1) -> APPROVE (TP)
    # 0.85 (y=0) -> APPROVE (FP: cost 5.0)
    # 0.55 (y=1) -> HUMAN_REVIEW (review: cost 0.5)
    # 0.20 (y=0) -> REJECT (TN)
    # 0.10 (y=1) -> REJECT (FN: cost 1.0)
    # Auto decisions = 4 * 0.05 = 0.20
    # Total cost = 5.0 + 1.0 + 0.5 + 0.20 = 6.70 -> expected_cost = 6.70 / 5 = 1.34
    y_true = np.array([1, 0, 1, 0, 1])
    y_prob = np.array([0.90, 0.85, 0.55, 0.20, 0.10])

    result = evaluate_policy_cost(y_true, y_prob, policy, costs)

    assert result["fp_cost_total"] == pytest.approx(5.0)
    assert result["fn_cost_total"] == pytest.approx(1.0)
    assert result["human_review_cost_total"] == pytest.approx(0.5)
    assert result["automated_ops_cost_total"] == pytest.approx(0.20)
    assert result["total_expected_cost"] == pytest.approx(6.70)
    assert result["expected_decision_cost"] == pytest.approx(1.34)
    assert result["review_volume"] == 1
    assert result["automated_coverage"] == pytest.approx(0.80)
    assert result["meets_capacity_constraint"] is True


def test_optimize_cost_thresholds_respects_review_capacity() -> None:
    """Recommended policy must never exceed max_review_rate."""
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    y_prob = np.array([0.92, 0.81, 0.15, 0.65, 0.72, 0.45, 0.60, 0.20, 0.88, 0.35])

    tight_costs = CostAssumptions(max_review_rate=0.20)
    grid_df, recommended = optimize_cost_thresholds(
        y_true=y_true,
        y_prob=y_prob,
        costs=tight_costs,
    )
    assert len(grid_df) > 10
    assert recommended["human_review_rate"] <= 0.20 + 1e-9
    assert recommended["meets_capacity_constraint"] is True


def test_run_cost_optimization_saves_artifacts_and_reports(tmp_path: Path) -> None:
    """End-to-end cost optimization writes recommended_policy.json, reports, and charts."""
    y_val = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    y_prob = np.array([0.91, 0.78, 0.22, 0.58, 0.84, 0.48, 0.62, 0.15, 0.88, 0.31])

    grid_df, named_df, payload = run_cost_optimization(
        y_val=y_val,
        y_val_prob=y_prob,
        root_dir=tmp_path,
    )

    assert len(grid_df) >= 80
    assert len(named_df) == 5
    assert payload["test_set_untouched"] is True
    assert payload["disclaimer"] == COST_DISCLAIMER
    assert len(payload["capacity_sensitivity"]) == 5

    rec_path = tmp_path / "artifacts" / "models" / "recommended_policy.json"
    assert rec_path.is_file()
    parsed = json.loads(rec_path.read_text(encoding="utf-8"))
    assert (
        parsed["recommended_policy"]["reject_threshold"]
        < (parsed["recommended_policy"]["approve_threshold"])
    )

    assert (tmp_path / "reports" / "cost_optimization_report.csv").is_file()
    assert (tmp_path / "reports" / "cost_optimization_report.json").is_file()
    assert (tmp_path / "reports" / "cost_optimization_report.md").is_file()
    for fig in payload["figures"]:
        assert Path(fig).is_file()
