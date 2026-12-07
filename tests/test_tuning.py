"""Tests for Phase 6 RandomizedSearchCV tuning and validation selection."""

import json
from pathlib import Path

import joblib
import numpy as np

from underwriting.evaluation.metrics import predict_positive_probability
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.models.tuning import get_search_spaces, tune_and_compare_models
from underwriting.utils.config import load_app_config, load_model_config


def test_get_search_spaces_covers_all_tunable_models() -> None:
    """Search spaces must exist for all 5 non-baseline models with classifier__ prefix."""
    spaces = get_search_spaces()
    expected = {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "hist_gradient_boosting",
        "xgboost",
    }
    assert set(spaces.keys()) == expected
    for params in spaces.values():
        assert all(key.startswith("classifier__") for key in params)


def test_tune_and_compare_models_saves_selected_model_and_reports(tmp_path: Path) -> None:
    """RandomizedSearchCV must tune models on train, select on val, and persist artifacts."""
    app_cfg = load_app_config()
    model_cfg = load_model_config()
    splits = load_splits()
    x_train, y_train, x_val, y_val, _, _ = extract_split_xy(splits)

    # Seed baseline CSV in tmp_path/reports to verify baseline-vs-tuned delta merging
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "model_comparison_baseline.csv").write_text(
        "model_name,val_roc_auc,val_brier_score\n"
        "logistic_regression,0.75,0.17\n"
        "xgboost,0.64,0.26\n",
        encoding="utf-8",
    )

    comparison_df, tuned_pipelines, summary = tune_and_compare_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        app_cfg=app_cfg,
        model_cfg=model_cfg,
        n_iter_override=2,
        cv_splits_override=2,
        root_dir=tmp_path,
    )

    assert len(comparison_df) == 6
    assert summary["test_set_untouched"] is True
    assert "delta_val_roc_auc" in comparison_df.columns

    selected_path = tmp_path / "artifacts" / "models" / "selected_model.json"
    assert selected_path.is_file()
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    assert selected["selection_split"] == "validation_only"
    assert selected["test_set_untouched"] is True
    assert Path(selected["artifact_path"]).is_file()

    # Reload selected pipeline and verify inference parity
    best_name = selected["model_name"]
    reloaded = joblib.load(selected["artifact_path"])
    probs_orig = predict_positive_probability(tuned_pipelines[best_name], x_val)
    probs_reload = predict_positive_probability(reloaded, x_val)
    assert np.allclose(probs_orig, probs_reload, atol=1e-12)

    assert (reports_dir / "model_comparison_tuned.csv").is_file()
    assert (reports_dir / "model_comparison_tuned.json").is_file()
    assert (reports_dir / "model_comparison_tuned.md").is_file()
