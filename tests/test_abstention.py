"""Tests for Phase 8 uncertainty-aware abstention and coverage-quality curves."""

from pathlib import Path

import numpy as np
import pytest

from underwriting.decision.abstention import (
    AbstentionPolicy,
    DecisionOutcome,
    apply_abstention_policy,
    compute_prediction_uncertainty,
    evaluate_abstention_policy,
    generate_coverage_quality_curve,
    run_abstention_analysis,
)
from underwriting.utils.exceptions import DecisionPolicyError


def test_abstention_policy_routing_and_boundaries() -> None:
    """Verify exact Approve, Reject, and Human Review routing including boundary values."""
    policy = AbstentionPolicy(name="test", approve_threshold=0.80, reject_threshold=0.30)
    probs = [0.80, 0.95, 0.50, 0.30, 0.10]

    decisions = apply_abstention_policy(probs, policy)
    assert decisions == [
        DecisionOutcome.APPROVE_RECOMMENDATION,
        DecisionOutcome.APPROVE_RECOMMENDATION,
        DecisionOutcome.HUMAN_REVIEW,
        DecisionOutcome.REJECT_RECOMMENDATION,
        DecisionOutcome.REJECT_RECOMMENDATION,
    ]

    sym_policy = AbstentionPolicy.from_confidence_threshold(0.85)
    assert sym_policy.approve_threshold == pytest.approx(0.85)
    assert sym_policy.reject_threshold == pytest.approx(0.15)


def test_abstention_policy_validation_errors() -> None:
    """Invalid thresholds or invalid probability arrays must raise DecisionPolicyError."""
    with pytest.raises(DecisionPolicyError):
        AbstentionPolicy(name="bad_order", approve_threshold=0.40, reject_threshold=0.60)

    with pytest.raises(DecisionPolicyError):
        AbstentionPolicy(name="bad_bounds", approve_threshold=1.0, reject_threshold=0.20)

    with pytest.raises(DecisionPolicyError):
        AbstentionPolicy.from_confidence_threshold(0.45)

    valid_policy = AbstentionPolicy(name="ok", approve_threshold=0.80, reject_threshold=0.20)
    with pytest.raises(DecisionPolicyError):
        apply_abstention_policy([-0.1, 0.5], valid_policy)


def test_evaluate_abstention_policy_exact_metrics() -> None:
    """Verify exact coverage, review rate, accuracy, precision, recall, and error rates."""
    policy = AbstentionPolicy(name="exact", approve_threshold=0.80, reject_threshold=0.30)
    # 5 samples:
    # idx 0: p=0.90, y=1 -> APPROVE (TP)
    # idx 1: p=0.85, y=0 -> APPROVE (FP = false approval)
    # idx 2: p=0.55, y=1 -> HUMAN_REVIEW
    # idx 3: p=0.20, y=0 -> REJECT (TN)
    # idx 4: p=0.10, y=1 -> REJECT (FN = false rejection)
    y_true = np.array([1, 0, 1, 0, 1])
    y_prob = np.array([0.90, 0.85, 0.55, 0.20, 0.10])

    metrics = evaluate_abstention_policy(y_true, y_prob, policy)

    assert metrics["total_count"] == 5
    assert metrics["auto_decision_count"] == 4
    assert metrics["human_review_count"] == 1
    assert metrics["overall_coverage"] == pytest.approx(0.80)
    assert metrics["human_review_rate"] == pytest.approx(0.20)
    # Auto subset has TP=1, FP=1, TN=1, FN=1
    assert metrics["auto_decision_accuracy"] == pytest.approx(0.50)
    assert metrics["auto_decision_precision"] == pytest.approx(0.50)
    assert metrics["auto_decision_recall"] == pytest.approx(0.50)
    assert metrics["error_rate"] == pytest.approx(0.50)
    assert metrics["false_approval_rate"] == pytest.approx(0.25)
    assert metrics["false_rejection_rate"] == pytest.approx(0.25)


def test_evaluate_abstention_full_abstention_handled_cleanly() -> None:
    """When 100% of samples go to human review, auto quality metrics must be None."""
    policy = AbstentionPolicy(name="strict", approve_threshold=0.99, reject_threshold=0.01)
    y_true = np.array([1, 0, 1])
    y_prob = np.array([0.70, 0.40, 0.60])

    metrics = evaluate_abstention_policy(y_true, y_prob, policy)
    assert metrics["overall_coverage"] == 0.0
    assert metrics["human_review_rate"] == 1.0
    assert metrics["auto_decision_accuracy"] is None
    assert metrics["error_rate"] is None


def test_compute_prediction_uncertainty_and_monotonic_coverage_curve() -> None:
    """Uncertainty frame computes margins/entropy; higher confidence reduces coverage."""
    policy = AbstentionPolicy(name="balanced", approve_threshold=0.80, reject_threshold=0.35)
    unc_df = compute_prediction_uncertainty([0.90, 0.55, 0.20], policy)

    assert list(unc_df["decision"]) == [
        DecisionOutcome.APPROVE_RECOMMENDATION.value,
        DecisionOutcome.HUMAN_REVIEW.value,
        DecisionOutcome.REJECT_RECOMMENDATION.value,
    ]
    assert unc_df.loc[1, "decision_boundary_margin"] < 0
    assert unc_df.loc[0, "decision_boundary_margin"] > 0

    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    y_prob = np.array([0.92, 0.81, 0.18, 0.34, 0.65, 0.48, 0.72, 0.25])
    curve_df = generate_coverage_quality_curve(y_true, y_prob)
    covs = curve_df["overall_coverage"].to_numpy()
    assert np.all(np.diff(covs) <= 1e-9)


def test_run_abstention_analysis_end_to_end(tmp_path: Path) -> None:
    """Run full Phase 8 analysis on real calibrated validation predictions into tmp_path."""
    # Ensure tmp_path has config-relative artifacts or pass real validation predictions
    policy_df, curve_df, payload = run_abstention_analysis(
        y_val=np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0]),
        y_val_prob=np.array([0.91, 0.78, 0.22, 0.39, 0.84, 0.48, 0.62, 0.15, 0.88, 0.31]),
        root_dir=tmp_path,
    )

    expected_policies = {
        "no_abstention_baseline",
        "conservative",
        "balanced",
        "quality_first",
        "high_coverage",
    }
    assert set(policy_df["policy_name"]) == expected_policies
    assert len(curve_df) == 19
    assert payload["test_set_untouched"] is True
    assert (tmp_path / "reports" / "abstention_policy_report.csv").is_file()
    assert (tmp_path / "reports" / "coverage_quality_curve.csv").is_file()
    assert (tmp_path / "reports" / "abstention_policy_report.json").is_file()
    assert (tmp_path / "reports" / "abstention_policy_report.md").is_file()
    for fig in payload["figures"]:
        assert Path(fig).is_file()
