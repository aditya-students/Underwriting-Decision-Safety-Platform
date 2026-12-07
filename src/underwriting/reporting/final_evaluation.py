"""Final locked held-out test-set evaluation without modifying models or thresholds."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from underwriting.calibration.calibrator import compute_expected_calibration_error
from underwriting.decision.abstention import AbstentionPolicy, build_named_policies
from underwriting.decision.cost_policy import CostAssumptions, evaluate_policy_cost
from underwriting.evaluation.metrics import (
    compute_classification_metrics,
    predict_positive_probability,
)
from underwriting.features.splitting import extract_split_xy, load_splits
from underwriting.utils.config import (
    AppConfig,
    ModelConfig,
    PolicyConfig,
    get_project_root,
    load_app_config,
    load_model_config,
    load_policy_config,
)
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_locked_test_set(
    app_cfg: AppConfig | None = None,
    model_cfg: ModelConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate frozen calibrated model and frozen validation-selected policy on X_test."""
    cfg = app_cfg or load_app_config()
    m_cfg = model_cfg or load_model_config()
    p_cfg = policy_cfg or load_policy_config()
    root = root_dir or get_project_root()

    splits = load_splits(root / cfg.paths.processed_dir / "splits")
    _, _, _, _, x_test, y_test = extract_split_xy(splits)
    y_test_arr = np.asarray(y_test, dtype=int)

    models_dir = root / cfg.paths.artifacts_dir / "models"
    cal_meta = json.loads((models_dir / "calibration_metadata.json").read_text(encoding="utf-8"))
    rec_meta = json.loads((models_dir / "recommended_policy.json").read_text(encoding="utf-8"))

    model = joblib.load(cal_meta["calibrated_model_path"])
    y_test_prob = predict_positive_probability(model, x_test)

    cls_metrics = compute_classification_metrics(y_true=y_test_arr, y_prob=y_test_prob)
    ece, mce, _ = compute_expected_calibration_error(
        y_true=y_test_arr,
        y_prob=y_test_prob,
        n_bins=m_cfg.calibration.ece_n_bins,
        strategy="uniform",
    )

    costs = CostAssumptions.from_policy_config(p_cfg)
    rec_pol_cfg = rec_meta["recommended_policy"]
    recommended_policy = AbstentionPolicy(
        name=str(rec_pol_cfg["name"]),
        approve_threshold=float(rec_pol_cfg["approve_threshold"]),
        reject_threshold=float(rec_pol_cfg["reject_threshold"]),
    )

    policies_to_eval = [recommended_policy, *build_named_policies(p_cfg)]
    policy_rows = [
        evaluate_policy_cost(y_true=y_test_arr, y_prob=y_test_prob, policy=pol, costs=costs)
        for pol in policies_to_eval
    ]
    policy_df = pd.DataFrame(policy_rows)

    reports_dir = root / cfg.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "final_test_evaluation.csv"
    json_path = reports_dir / "final_test_evaluation.json"
    md_path = reports_dir / "final_test_evaluation.md"

    policy_df.to_csv(csv_path, index=False)

    payload: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "split": "held_out_test",
        "n_test_samples": int(len(y_test_arr)),
        "frozen_model_name": cal_meta["base_model_name"],
        "frozen_calibration_method": cal_meta["selected_calibration_method"],
        "test_classification_metrics": {
            **cls_metrics,
            "ece": ece,
            "mce": mce,
        },
        "locked_recommended_policy_test_results": policy_rows[0],
        "all_policy_test_results": policy_rows,
        "note": (
            "Model, calibration, and thresholds were frozen prior to this evaluation; "
            "no hyperparameter or threshold tuning occurred on the test set."
        ),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rec_res = policy_rows[0]
    pol_rows_md = "\n".join(
        f"| `{r['policy_name']}` | [{r['reject_threshold']:.2f}, {r['approve_threshold']:.2f}] | "
        f"{r['overall_coverage']:.1%} | {r['human_review_rate']:.1%} | "
        f"{r['auto_decision_accuracy'] if r['auto_decision_accuracy'] is not None else 'N/A'} | "
        f"{r['false_approval_rate'] if r['false_approval_rate'] is not None else 'N/A'} | "
        f"{r['expected_decision_cost']:.4f} |"
        for r in policy_rows
    )

    markdown = f"""# Final Locked Held-Out Test Evaluation

> **Zero-Leakage Guarantee:** This evaluation ran **once** on the held-out test set (`n={len(y_test_arr)}`) after freezing the model (`{cal_meta["base_model_name"]}`), calibration (`{cal_meta["selected_calibration_method"]}`), and thresholds (`reject <= {recommended_policy.reject_threshold:.2f}`, `approve >= {recommended_policy.approve_threshold:.2f}`).

## Overall Test Set Discrimination & Calibration (`threshold = 0.50`)
- **ROC-AUC:** `{cls_metrics["roc_auc"]:.4f}`
- **PR-AUC:** `{cls_metrics["pr_auc"]:.4f}`
- **Accuracy:** `{cls_metrics["accuracy"]:.4f}` | **Precision:** `{cls_metrics["precision"]:.4f}` | **Recall:** `{cls_metrics["recall"]:.4f}` | **F1:** `{cls_metrics["f1_score"]:.4f}`
- **Brier Score:** `{cls_metrics["brier_score"]:.4f}` | **Log Loss:** `{cls_metrics["log_loss"]:.4f}`
- **ECE (10 uniform bins):** `{ece:.4f}` | **MCE:** `{mce:.4f}`

## Locked Abstention & Hypothetical Cost Results on Held-Out Test Set
- **Recommended Policy (`{rec_res["policy_name"]}`):** Coverage `{rec_res["overall_coverage"]:.1%}`, Human Review Rate `{rec_res["human_review_rate"]:.1%}`, Auto Accuracy `{rec_res["auto_decision_accuracy"]}`, False Approval Rate `{rec_res["false_approval_rate"]}`, Expected Cost `{rec_res["expected_decision_cost"]:.4f}`

| Policy | Review Band | Coverage | Human Review Rate | Auto Accuracy | False Approval Rate | Expected Cost / App |
|---|---|---:|---:|---:|---:|---:|
{pol_rows_md}
"""
    md_path.write_text(markdown, encoding="utf-8")

    logger.info(
        "Locked test evaluation complete | test_auc=%.4f | test_brier=%.4f | test_ece=%.4f | "
        "rec_coverage=%.1f%% | rec_auto_acc=%s",
        cls_metrics["roc_auc"],
        cls_metrics["brier_score"],
        ece,
        rec_res["overall_coverage"] * 100.0,
        rec_res["auto_decision_accuracy"],
    )
    return policy_df, payload
