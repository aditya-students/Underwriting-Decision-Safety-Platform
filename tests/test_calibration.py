"""Tests for Phase 7 probability calibration, ECE math, and reliability plots."""

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from underwriting.calibration.calibrator import (
    calibrate_and_evaluate,
    compute_expected_calibration_error,
    evaluate_ece_binning_sensitivity,
    fit_calibrated_pipeline,
)
from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import load_app_config, load_model_config
from underwriting.utils.exceptions import CalibrationError


def test_ece_perfect_and_known_miscalibrated_cases() -> None:
    """ECE must equal 0.0 when empirical frequencies match bin means, and match exact math."""
    # Bin 1 (0.2): 5 samples, 1 positive (freq=0.2); Bin 9 (0.8): 5 samples, 4 positive (freq=0.8)
    y_true_perfect = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 0])
    y_prob_perfect = np.array([0.2] * 5 + [0.8] * 5)
    ece_perf, mce_perf, bins_df = compute_expected_calibration_error(
        y_true_perfect, y_prob_perfect, n_bins=10
    )
    assert ece_perf == pytest.approx(0.0, abs=1e-9)
    assert mce_perf == pytest.approx(0.0, abs=1e-9)
    assert int(bins_df["count"].sum()) == 10

    # Hand-calculated miscalibrated case with boundary 0.0 and 1.0 included:
    # 4 samples in bin [0.0, 0.5]: probs [0.0, 0.2, 0.2, 0.4] -> mean=0.2, y=[1, 0, 0, 0] -> freq=0.25 -> gap=0.05
    # 2 samples in bin (0.5, 1.0]: probs [0.9, 1.0] -> mean=0.95, y=[1, 0] -> freq=0.50 -> gap=0.45
    # ECE = (4/6)*0.05 + (2/6)*0.45 = 0.033333... + 0.15 = 0.183333...
    y_true_bad = np.array([1, 0, 0, 0, 1, 0])
    y_prob_bad = np.array([0.0, 0.2, 0.2, 0.4, 0.9, 1.0])
    ece_bad, mce_bad, _ = compute_expected_calibration_error(y_true_bad, y_prob_bad, n_bins=2)
    assert ece_bad == pytest.approx(11 / 60, abs=1e-5)
    assert mce_bad == pytest.approx(0.45, abs=1e-5)


def test_ece_validation_errors_and_quantile_sensitivity() -> None:
    """Invalid inputs raise CalibrationError; sensitivity checks uniform vs quantile bins."""
    with pytest.raises(CalibrationError, match="n_bins"):
        compute_expected_calibration_error([0, 1], np.array([0.2, 0.8]), n_bins=1)

    with pytest.raises(CalibrationError, match="equal length"):
        compute_expected_calibration_error([0, 1], np.array([0.5]))

    with pytest.raises(CalibrationError, match="\\[0.0, 1.0\\]"):
        compute_expected_calibration_error([0, 1], np.array([-0.1, 0.8]))

    with pytest.raises(CalibrationError, match="binary values"):
        compute_expected_calibration_error([0, 2], np.array([0.2, 0.8]))

    with pytest.raises(CalibrationError, match="Unsupported binning strategy"):
        compute_expected_calibration_error([0, 1], np.array([0.2, 0.8]), strategy="invalid")

    sens_df = evaluate_ece_binning_sensitivity(
        y_true=np.array([0, 1, 0, 1, 1, 0, 1, 1]),
        y_prob=np.array([0.1, 0.9, 0.3, 0.7, 0.8, 0.4, 0.6, 0.85]),
        bin_counts=(2, 4),
    )
    assert len(sens_df) == 4
    assert set(sens_df["strategy"]) == {"uniform", "quantile"}


def test_fit_calibrated_pipeline_rejects_invalid_method() -> None:
    """Unsupported calibration method must raise CalibrationError."""
    splits = load_splits()
    x_train, y_train, _, _, _, _ = extract_split_xy(splits)
    selected = json.loads(Path("artifacts/models/selected_model.json").read_text(encoding="utf-8"))
    base_pipeline = joblib.load(selected["artifact_path"])

    with pytest.raises(CalibrationError, match="Unsupported calibration method"):
        fit_calibrated_pipeline(base_pipeline, x_train, y_train, method="platt_unknown")


def test_calibrate_and_evaluate_end_to_end(tmp_path: Path) -> None:
    """Calibration compares uncalibrated, sigmoid, isotonic on X_val without touching X_test."""
    app_cfg = load_app_config()
    model_cfg = load_model_config()
    splits = load_splits()
    x_train, y_train, x_val, y_val, _, _ = extract_split_xy(splits)

    selected = json.loads(Path("artifacts/models/selected_model.json").read_text(encoding="utf-8"))
    base_pipeline = joblib.load(selected["artifact_path"])

    summary_df, models, metadata = calibrate_and_evaluate(
        base_pipeline=base_pipeline,
        model_name=str(selected["model_name"]),
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        app_cfg=app_cfg,
        model_cfg=model_cfg,
        root_dir=tmp_path,
    )

    assert set(summary_df["method"]) == {"uncalibrated", "sigmoid", "isotonic"}
    assert metadata["calibration_fit_split"] == "train_only_cv"
    assert metadata["evaluation_split"] == "validation_only"
    assert metadata["test_set_untouched"] is True
    assert len(metadata["ece_limitations"]) >= 3

    best_path = Path(metadata["calibrated_model_path"])
    assert best_path.is_file()
    reloaded = joblib.load(best_path)
    best_method = metadata["selected_calibration_method"]
    assert np.allclose(
        predict_positive_probability(models[best_method], x_val),
        predict_positive_probability(reloaded, x_val),
        atol=1e-12,
    )

    assert (tmp_path / "reports" / "calibration_report.csv").is_file()
    assert (tmp_path / "reports" / "calibration_report.json").is_file()
    assert (tmp_path / "reports" / "calibration_report.md").is_file()
    for fig_path in metadata["figures"]:
        assert Path(fig_path).is_file()
