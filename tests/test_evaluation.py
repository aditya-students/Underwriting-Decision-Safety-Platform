"""Tests for Phase 5 evaluation metrics and comparison charts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from underwriting.evaluation.metrics import (
    compute_classification_metrics,
    plot_model_comparison,
)


def test_compute_classification_metrics_exact_values() -> None:
    """Verify accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC, Brier."""
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.1])

    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)

    # Predictions at 0.5: [1, 1, 1, 0] -> TP=2, FP=1, FN=0, TN=1
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["tn"] == 1
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1_score"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    # Brier = ((0.1)^2 + (0.2)^2 + (0.7)^2 + (0.1)^2) / 4 = 0.55 / 4 = 0.1375
    assert metrics["brier_score"] == pytest.approx(0.1375, abs=1e-4)
    assert metrics["log_loss"] > 0.0


def test_compute_classification_metrics_single_class_fallback() -> None:
    """Single-class label arrays must not raise errors during ROC/PR calculation."""
    y_true = np.array([1, 1, 1])
    y_prob = np.array([0.8, 0.7, 0.9])
    metrics = compute_classification_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == 0.5
    assert metrics["pr_auc"] == 0.0


def test_plot_model_comparison_creates_png_and_html(tmp_path: Path) -> None:
    """Comparison plotting helper must write metrics, ROC/PR, and time figures."""
    comparison_df = pd.DataFrame(
        [
            {
                "model_name": "model_a",
                "val_roc_auc": 0.80,
                "val_pr_auc": 0.88,
                "val_f1_score": 0.82,
                "val_brier_score": 0.16,
                "fit_time_seconds": 0.12,
            },
            {
                "model_name": "model_b",
                "val_roc_auc": 0.75,
                "val_pr_auc": 0.84,
                "val_f1_score": 0.79,
                "val_brier_score": 0.19,
                "fit_time_seconds": 0.35,
            },
        ]
    )
    y_val = np.array([1, 0, 1, 0, 1, 0])
    probs = {
        "model_a": np.array([0.85, 0.20, 0.75, 0.40, 0.90, 0.15]),
        "model_b": np.array([0.70, 0.35, 0.65, 0.45, 0.80, 0.25]),
    }

    paths = plot_model_comparison(
        comparison_df=comparison_df,
        val_probabilities=probs,
        y_val=y_val,
        figures_dir=tmp_path,
        filename_prefix="test",
    )

    assert len(paths) == 4
    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0
