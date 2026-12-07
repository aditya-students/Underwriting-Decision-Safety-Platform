"""Tests for Phase 11 locked test evaluation and Model Card generation."""

import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.models.registry import wrap_estimator_in_pipeline
from underwriting.reporting.final_evaluation import evaluate_locked_test_set
from underwriting.reporting.model_card import generate_model_card_and_reports


def test_evaluate_locked_test_set_and_generate_model_card(tmp_path: Path) -> None:
    """Verify locked test evaluation and full Model Card/report bundle generation."""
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
    pipe = wrap_estimator_in_pipeline(LogisticRegression(max_iter=500, random_state=42))
    pipe.fit(x_train, y_train)

    models_dir = tmp_path / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    cal_path = models_dir / "calibrated_model.joblib"
    joblib.dump(pipe, cal_path)

    (models_dir / "selected_model.json").write_text(
        json.dumps(
            {
                "selected_at_utc": "2026-12-07T12:00:00Z",
                "model_name": "logistic_regression",
                "best_params": {"C": 0.25},
                "cv_best_roc_auc": 0.78,
                "validation_metrics": {"roc_auc": 0.77, "pr_auc": 0.86, "brier_score": 0.16},
            }
        ),
        encoding="utf-8",
    )
    (models_dir / "calibration_metadata.json").write_text(
        json.dumps(
            {
                "base_model_name": "logistic_regression",
                "selected_calibration_method": "uncalibrated",
                "calibrated_model_path": str(cal_path),
                "ece_limitations": ["Binning sensitivity."],
                "results": [{"method": "uncalibrated", "val_brier_score": 0.16}],
            }
        ),
        encoding="utf-8",
    )
    (models_dir / "recommended_policy.json").write_text(
        json.dumps(
            {
                "recommended_policy": {
                    "name": "recommended_cost_optimal",
                    "approve_threshold": 0.80,
                    "reject_threshold": 0.45,
                    "automated_coverage": 0.60,
                    "human_review_rate": 0.40,
                    "auto_decision_accuracy": 0.83,
                    "false_approval_rate": 0.10,
                    "expected_decision_cost": 0.52,
                }
            }
        ),
        encoding="utf-8",
    )

    policy_df, eval_payload = evaluate_locked_test_set(root_dir=tmp_path)
    assert len(policy_df) == 6
    assert eval_payload["split"] == "held_out_test"
    assert eval_payload["n_test_samples"] == 150
    assert (tmp_path / "reports" / "final_test_evaluation.csv").is_file()
    assert (tmp_path / "reports" / "final_test_evaluation.json").is_file()
    assert (tmp_path / "reports" / "final_test_evaluation.md").is_file()

    result = generate_model_card_and_reports(root_dir=tmp_path)
    card = result["model_card"]
    for required_key in (
        "dataset_provenance",
        "model_version",
        "training_timestamp_utc",
        "random_seed",
        "feature_list",
        "model_details",
        "decision_thresholds",
        "evaluation_metrics",
        "known_limitations",
    ):
        assert required_key in card

    for path_str in result["paths"].values():
        assert Path(path_str).is_file()

    html_text = Path(result["paths"]["model_card_html"]).read_text(encoding="utf-8")
    assert "Educational Decision-Support Demonstration" in html_text
