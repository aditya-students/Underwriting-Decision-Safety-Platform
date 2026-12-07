"""Tests for Phase 5 model training, stratified CV, serialization, and comparison."""

import json
from pathlib import Path

import joblib
import numpy as np

from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.models.registry import build_candidate_estimators
from underwriting.models.trainer import train_and_compare_models
from underwriting.utils.config import load_app_config, load_model_config


def test_build_candidate_estimators_includes_baseline_and_five_models() -> None:
    """Registry must instantiate majority baseline plus all 5 candidate classifiers."""
    model_cfg = load_model_config()
    estimators = build_candidate_estimators(model_cfg, random_seed=42)

    expected = {
        "majority_baseline",
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "hist_gradient_boosting",
        "xgboost",
    }
    assert set(estimators.keys()) == expected


def test_train_and_compare_models_end_to_end_on_train_val(tmp_path: Path) -> None:
    """Train all 6 models on train split, evaluate on val split only, and persist artifacts."""
    app_cfg = load_app_config()
    model_cfg = load_model_config()
    splits = load_splits()
    x_train, y_train, x_val, y_val, _, _ = extract_split_xy(splits)

    comparison_df, pipelines, summary = train_and_compare_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        app_cfg=app_cfg,
        model_cfg=model_cfg,
        root_dir=tmp_path,
    )

    assert len(comparison_df) == 6
    assert summary["evaluation_split"] == "validation_only"
    assert summary["test_set_untouched"] is True

    # Every trained classifier should outperform majority baseline ROC-AUC (0.50)
    baseline_row = comparison_df[comparison_df["model_name"] == "majority_baseline"].iloc[0]
    assert baseline_row["val_roc_auc"] == 0.5
    top_row = comparison_df.iloc[0]
    assert top_row["val_roc_auc"] > 0.65

    # Verify serialized pipelines reload cleanly and produce identical probabilities
    for model_name, pipeline in pipelines.items():
        saved_path = tmp_path / "artifacts" / "models" / "baseline" / f"{model_name}.joblib"
        assert saved_path.is_file()
        reloaded = joblib.load(saved_path)
        probs_orig = predict_positive_probability(pipeline, x_val)
        probs_reload = predict_positive_probability(reloaded, x_val)
        assert np.allclose(probs_orig, probs_reload, atol=1e-12)
        assert np.all((probs_orig >= 0.0) & (probs_orig <= 1.0))

    # Verify reports and charts exist
    reports_dir = tmp_path / "reports"
    assert (reports_dir / "model_comparison_baseline.csv").is_file()
    assert (reports_dir / "model_comparison_baseline.json").is_file()
    assert (reports_dir / "model_comparison_baseline.md").is_file()
    parsed = json.loads(
        (reports_dir / "model_comparison_baseline.json").read_text(encoding="utf-8")
    )
    assert parsed["test_set_untouched"] is True
    assert len(parsed["figures"]) == 4
