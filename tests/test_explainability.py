"""Tests for Phase 10 SHAP global, local, and multi-model explainability."""

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from underwriting.explainability.shap_explainer import (
    SHAP_DISCLAIMER,
    explain_pipeline,
    explain_single_instance,
    run_shap_analysis,
)
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.models.registry import wrap_estimator_in_pipeline


def test_explain_pipeline_linear_and_tree_models() -> None:
    """LinearExplainer and TreeExplainer must return aligned SHAP shapes and rankings."""
    splits = load_splits()
    x_train, y_train, x_val, _, _, _ = extract_split_xy(splits)

    lr_pipe = wrap_estimator_in_pipeline(LogisticRegression(max_iter=500, random_state=42))
    lr_pipe.fit(x_train, y_train)
    lr_res = explain_pipeline(
        model=lr_pipe,
        model_name="logistic_regression",
        x_background=x_train,
        x_explain=x_val.iloc[:15],
    )
    assert lr_res.explainer_type == "LinearExplainer"
    assert lr_res.shap_values.shape == (15, len(lr_res.feature_names))
    assert (lr_res.global_importance_df["mean_abs_shap"] >= 0.0).all()

    xgb_pipe = wrap_estimator_in_pipeline(
        XGBClassifier(n_estimators=15, max_depth=3, eval_metric="logloss", random_state=42)
    )
    xgb_pipe.fit(x_train, y_train)
    xgb_res = explain_pipeline(
        model=xgb_pipe,
        model_name="xgboost",
        x_background=x_train,
        x_explain=x_val.iloc[:15],
    )
    assert xgb_res.explainer_type == "TreeExplainer"
    assert xgb_res.shap_values.shape == (15, len(xgb_res.feature_names))


def test_explain_single_instance_and_calibrated_wrapper() -> None:
    """Single-instance explanation works on CalibratedClassifierCV and rejects multi-row input."""
    splits = load_splits()
    x_train, y_train, x_val, _, _, _ = extract_split_xy(splits)

    base_pipe = wrap_estimator_in_pipeline(LogisticRegression(max_iter=500, random_state=42))
    cal_model = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=2)
    cal_model.fit(x_train, y_train)

    local = explain_single_instance(
        model=cal_model,
        model_name="calibrated_lr",
        x_background=x_train,
        x_instance=x_val.iloc[[0]],
        top_k=5,
    )
    assert 0.0 <= local["predicted_prob_good"] <= 1.0
    assert len(local["top_contributions"]) == 5
    assert local["disclaimer"] == SHAP_DISCLAIMER

    with pytest.raises(ValueError, match="exactly 1 row"):
        explain_single_instance(cal_model, "calibrated_lr", x_train, x_val.iloc[:2])


def test_run_shap_analysis_end_to_end(tmp_path: Path) -> None:
    """Full SHAP workflow writes global CSV, JSON/MD reports, and PNG/HTML charts."""
    splits = load_splits()
    splits_dir = tmp_path / "data" / "processed" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    splits.train_df.to_parquet(splits_dir / "train.parquet", index=False)
    splits.val_df.to_parquet(splits_dir / "val.parquet", index=False)
    splits.test_df.to_parquet(splits_dir / "test.parquet", index=False)
    (splits_dir / "split_metadata.json").write_text(
        json.dumps({"random_seed": 42}), encoding="utf-8"
    )

    x_train, y_train, _, _, _, _ = extract_split_xy(splits)
    models_dir = tmp_path / "artifacts" / "models"
    tuned_dir = models_dir / "tuned"
    tuned_dir.mkdir(parents=True, exist_ok=True)

    lr_pipe = wrap_estimator_in_pipeline(LogisticRegression(max_iter=500, random_state=42))
    lr_pipe.fit(x_train, y_train)
    cal_path = models_dir / "calibrated_model.joblib"
    joblib.dump(lr_pipe, cal_path)

    xgb_pipe = wrap_estimator_in_pipeline(
        XGBClassifier(n_estimators=15, max_depth=3, eval_metric="logloss", random_state=42)
    )
    xgb_pipe.fit(x_train, y_train)
    joblib.dump(xgb_pipe, tuned_dir / "xgboost.joblib")

    (models_dir / "calibration_metadata.json").write_text(
        json.dumps(
            {
                "base_model_name": "logistic_regression",
                "calibrated_model_path": str(cal_path),
            }
        ),
        encoding="utf-8",
    )

    comp_df, payload = run_shap_analysis(root_dir=tmp_path)
    assert set(comp_df["model_name"]) == {"logistic_regression", "xgboost"}
    assert payload["test_set_untouched"] is True
    assert (tmp_path / "reports" / "shap_global_importance.csv").is_file()
    assert (tmp_path / "reports" / "shap_report.json").is_file()
    assert (tmp_path / "reports" / "shap_report.md").is_file()
    for fig in payload["figures"]:
        assert Path(fig).is_file()
        assert np.isfinite(Path(fig).stat().st_size)
