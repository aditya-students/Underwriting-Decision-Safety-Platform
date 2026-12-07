"""Automated Model Card, Dataset Documentation, and Evaluation Summary generation."""

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from underwriting.data.schema import (
    CATEGORICAL_FEATURES,
    DATASET_PROVENANCE,
    FEATURE_COLUMN_ORDER,
    NUMERICAL_FEATURES,
)
from underwriting.utils.config import AppConfig, get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    """Load JSON artifact when present, returning empty dict otherwise."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, dict) else {}


def generate_dataset_documentation(
    provenance: dict[str, Any],
    quality_report: dict[str, Any],
    reports_dir: Path,
) -> Path:
    """Write standalone dataset documentation Markdown from provenance and schema."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    doc_path = reports_dir / "dataset_documentation.md"

    feature_rows = []
    for idx, feat in enumerate(FEATURE_COLUMN_ORDER, start=1):
        if feat in NUMERICAL_FEATURES:
            spec_num = NUMERICAL_FEATURES[feat]
            feature_rows.append(
                f"| {idx} | `{feat}` | Numerical | {spec_num.description} | "
                f"[{spec_num.min_value}, {spec_num.max_value}] |"
            )
        else:
            spec_cat = CATEGORICAL_FEATURES[feat]
            codes = ", ".join(spec_cat.allowed_codes.keys())
            feature_rows.append(
                f"| {idx} | `{feat}` | Categorical | {spec_cat.description} | `{codes}` |"
            )

    limitations = "\n".join(f"- {item}" for item in provenance.get("limitations_and_biases", []))
    table_body = "\n".join(feature_rows)

    markdown = f"""# Dataset Documentation: {provenance.get("title", "UCI German Credit")}

> **Intended Use:** {provenance.get("intended_use")}

## 1. Provenance & Usage Terms
- **Source:** {provenance.get("source")} ([Dataset #{provenance.get("uci_dataset_id")}]({provenance.get("url")}))
- **Donor:** {provenance.get("donor")}
- **License:** {provenance.get("license")}
- **Raw SHA-256:** `{provenance.get("raw_file_sha256", quality_report.get("raw_file_sha256", "N/A"))}`
- **Instances:** `{provenance.get("num_instances", 1000)}` | **Features:** `{provenance.get("num_features", 20)}` (`7` numerical, `13` categorical)

## 2. Target Variable Mapping (`credit_risk`)
- Raw `1` -> `"good"` (`credit_risk_binary = 1`, positive class; `700` instances = `70.0%`)
- Raw `2` -> `"bad"` (`credit_risk_binary = 0`, negative class; `300` instances = `30.0%`)
- Documented original cost asymmetry (`german.doc`): misclassifying actual `bad` (`2`) as `good` (`1`) carries `5x` the cost of misclassifying actual `good` (`1`) as `bad` (`2`).

## 3. Feature Schema (20 Original Attributes)
| # | Feature | Type | Description | Domain / Codes |
|---:|---|---|---|---|
{table_body}

## 4. Data Quality Snapshot
- **Validation Passed:** `{quality_report.get("is_valid", "N/A")}`
- **Missing Values:** `{quality_report.get("missing_values_total", "N/A")}`
- **Exact Duplicates:** `{quality_report.get("duplicate_rows_count", "N/A")}`

## 5. Known Biases & Limitations
{limitations}
"""
    doc_path.write_text(markdown, encoding="utf-8")
    return doc_path


def generate_evaluation_summary(
    tuned_report: dict[str, Any],
    cal_report: dict[str, Any],
    abst_report: dict[str, Any],
    cost_report: dict[str, Any],
    test_eval: dict[str, Any],
    reports_dir: Path,
) -> Path:
    """Write consolidated evaluation summary across validation and locked test splits."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "evaluation_summary.md"

    selected = tuned_report.get("selected_model", {})
    val_metrics = selected.get("validation_metrics", {})
    test_metrics = test_eval.get("test_classification_metrics", {})
    rec_pol = cost_report.get("recommended_policy", {})
    locked_test_pol = test_eval.get("locked_recommended_policy_test_results", {})

    markdown = f"""# End-to-End Evaluation Summary

## 1. Selected Model & Hyperparameters
- **Model:** `{selected.get("model_name", "N/A")}`
- **Calibration Method:** `{cal_report.get("selected_calibration_method", "N/A")}`
- **Best Hyperparameters:** `{selected.get("best_params", {})}`
- **Random Seed:** `{tuned_report.get("random_seed", 42)}`

## 2. Validation vs. Held-Out Test Performance (`threshold = 0.50`)
| Metric | Validation (`n=150`) | Held-Out Test (`n={test_eval.get("n_test_samples", 150)}`) |
|---|---:|---:|
| ROC-AUC | {val_metrics.get("roc_auc", "N/A")} | {test_metrics.get("roc_auc", "N/A")} |
| PR-AUC | {val_metrics.get("pr_auc", "N/A")} | {test_metrics.get("pr_auc", "N/A")} |
| Accuracy | {val_metrics.get("accuracy", "N/A")} | {test_metrics.get("accuracy", "N/A")} |
| F1-Score | {val_metrics.get("f1_score", "N/A")} | {test_metrics.get("f1_score", "N/A")} |
| Brier Score | {val_metrics.get("brier_score", "N/A")} | {test_metrics.get("brier_score", "N/A")} |
| Log Loss | {val_metrics.get("log_loss", "N/A")} | {test_metrics.get("log_loss", "N/A")} |
| ECE (10 uniform bins) | - | {test_metrics.get("ece", "N/A")} |

## 3. Recommended Abstention & Cost Policy (`reject <= {rec_pol.get("reject_threshold")}`, `approve >= {rec_pol.get("approve_threshold")}`)
| Metric | Validation | Held-Out Test |
|---|---:|---:|
| Automated Coverage | {rec_pol.get("automated_coverage", "N/A")} | {locked_test_pol.get("overall_coverage", "N/A")} |
| Human Review Rate | {rec_pol.get("human_review_rate", "N/A")} | {locked_test_pol.get("human_review_rate", "N/A")} |
| Auto-Decision Accuracy | {rec_pol.get("auto_decision_accuracy", "N/A")} | {locked_test_pol.get("auto_decision_accuracy", "N/A")} |
| False Approval Rate | {rec_pol.get("false_approval_rate", "N/A")} | {locked_test_pol.get("false_approval_rate", "N/A")} |
| Expected Cost / App (Hypothetical) | {rec_pol.get("expected_decision_cost", "N/A")} | {locked_test_pol.get("expected_decision_cost", "N/A")} |

- **Abstention Policies Evaluated on Validation:** `{len(abst_report.get("policies", []))}`
"""
    summary_path.write_text(markdown, encoding="utf-8")
    return summary_path


def generate_model_card_and_reports(
    app_cfg: AppConfig | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate machine-readable and human-readable Model Card + consolidated reports."""
    cfg = app_cfg or load_app_config()
    root = root_dir or get_project_root()

    processed_dir = root / cfg.paths.processed_dir
    models_dir = root / cfg.paths.artifacts_dir / "models"
    artifacts_dir = root / cfg.paths.artifacts_dir
    reports_dir = root / cfg.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    provenance = _read_json_if_exists(processed_dir / "dataset_provenance.json") or dict(
        DATASET_PROVENANCE
    )
    feature_meta = _read_json_if_exists(artifacts_dir / "feature_metadata.json")
    quality_report = _read_json_if_exists(reports_dir / "data_quality_report.json")
    tuned_report = _read_json_if_exists(reports_dir / "model_comparison_tuned.json")
    selected_meta = _read_json_if_exists(models_dir / "selected_model.json")
    cal_meta = _read_json_if_exists(models_dir / "calibration_metadata.json")
    abst_report = _read_json_if_exists(reports_dir / "abstention_policy_report.json")
    cost_meta = _read_json_if_exists(models_dir / "recommended_policy.json")
    shap_report = _read_json_if_exists(reports_dir / "shap_report.json")
    fairness_report = _read_json_if_exists(reports_dir / "fairness_report.json")
    test_eval = _read_json_if_exists(reports_dir / "final_test_evaluation.json")

    dataset_doc_path = generate_dataset_documentation(provenance, quality_report, reports_dir)
    eval_summary_path = generate_evaluation_summary(
        tuned_report=tuned_report,
        cal_report=cal_meta,
        abst_report=abst_report,
        cost_report=cost_meta,
        test_eval=test_eval,
        reports_dir=reports_dir,
    )

    known_limitations = [
        *provenance.get("limitations_and_biases", []),
        *cal_meta.get("ece_limitations", []),
        *fairness_report.get("limitations", []),
        "Educational demonstration only: does NOT make real lending decisions or grant legal compliance.",
        "Decision costs are hypothetical demonstration assumptions, not financial loss estimates.",
        "SHAP attributions do not prove causality or constitute legally sufficient adverse-action notices.",
    ]

    model_card: dict[str, Any] = {
        "model_card_version": "1.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "project_name": cfg.project.name,
        "model_version": cfg.project.version,
        "training_timestamp_utc": selected_meta.get("selected_at_utc"),
        "random_seed": cfg.project.random_seed,
        "dataset_provenance": provenance,
        "feature_list": {
            "raw_features": feature_meta.get("raw_input_features", list(FEATURE_COLUMN_ORDER)),
            "engineered_features": feature_meta.get("engineered_features", []),
            "n_transformed_features": feature_meta.get("n_transformed_features"),
            "transformed_feature_names": feature_meta.get("transformed_feature_names", []),
        },
        "model_details": {
            "selected_model": selected_meta.get("model_name"),
            "hyperparameters": selected_meta.get("best_params", {}),
            "cv_best_roc_auc": selected_meta.get("cv_best_roc_auc"),
            "calibration_method": cal_meta.get("selected_calibration_method"),
        },
        "decision_thresholds": cost_meta.get("recommended_policy", {}),
        "evaluation_metrics": {
            "validation": selected_meta.get("validation_metrics", {}),
            "calibration_validation": cal_meta.get("results", []),
            "abstention_validation": abst_report.get("policies", []),
            "cost_optimization_validation": cost_meta.get("recommended_policy", {}),
            "held_out_test": test_eval,
        },
        "explainability_summary": {
            "explainer_type": shap_report.get("explainer_type"),
            "models_compared": shap_report.get("models_compared", []),
            "top_5_features": shap_report.get("top_15_global_features", [])[:5],
        },
        "fairness_summary": {
            "min_subgroup_size": fairness_report.get("min_subgroup_size"),
            "attribute_disparities": fairness_report.get("attribute_disparities", []),
        },
        "known_limitations": known_limitations,
        "generated_reports": {
            "dataset_documentation": str(dataset_doc_path),
            "evaluation_summary": str(eval_summary_path),
            "data_quality": str(reports_dir / "data_quality_report.md"),
            "eda": str(reports_dir / "eda_report.md"),
            "calibration": str(reports_dir / "calibration_report.md"),
            "abstention": str(reports_dir / "abstention_policy_report.md"),
            "cost_optimization": str(reports_dir / "cost_optimization_report.md"),
            "shap": str(reports_dir / "shap_report.md"),
            "fairness": str(reports_dir / "fairness_report.md"),
            "final_test_evaluation": str(reports_dir / "final_test_evaluation.md"),
        },
    }

    card_json_path = reports_dir / "model_card.json"
    card_md_path = reports_dir / "model_card.md"
    card_html_path = reports_dir / "model_card.html"

    card_json_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    top_shap_lines = "\n".join(
        f"- `{f['feature']}` (Mean |SHAP| = `{f['mean_abs_shap']:.4f}`)"
        for f in model_card["explainability_summary"]["top_5_features"]
    )
    lim_lines = "\n".join(f"- {lim}" for lim in known_limitations)
    test_cls = test_eval.get("test_classification_metrics", {})
    test_pol = test_eval.get("locked_recommended_policy_test_results", {})

    markdown = f"""# Model Card: {cfg.project.name}

> **Educational Decision-Support Disclaimer:** Strictly an educational ML engineering demonstration built on a historical benchmark. Not intended for live lending decisions or legal compliance.

## 1. Model Identity & Provenance
- **Model Version:** `{model_card["model_version"]}`
- **Training / Selection Timestamp (UTC):** `{model_card["training_timestamp_utc"]}`
- **Random Seed:** `{model_card["random_seed"]}`
- **Selected Model:** `{model_card["model_details"]["selected_model"]}`
- **Hyperparameters:** `{model_card["model_details"]["hyperparameters"]}`
- **Calibration Method:** `{model_card["model_details"]["calibration_method"]}`
- **Dataset:** {provenance.get("title")} ([UCI #{provenance.get("uci_dataset_id")}]({provenance.get("url")}), `{provenance.get("license")}`)

## 2. Features
- **Raw Attributes:** `{len(model_card["feature_list"]["raw_features"])}` ({", ".join(model_card["feature_list"]["raw_features"])})
- **Engineered Features:** `{len(model_card["feature_list"]["engineered_features"])}` ({", ".join(model_card["feature_list"]["engineered_features"])})
- **Total Transformed Features:** `{model_card["feature_list"]["n_transformed_features"]}`

## 3. Decision Thresholds (Recommended Policy)
- **Reject Threshold:** `<= {model_card["decision_thresholds"].get("reject_threshold")}` (`REJECT_RECOMMENDATION`)
- **Approve Threshold:** `>= {model_card["decision_thresholds"].get("approve_threshold")}` (`APPROVE_RECOMMENDATION`)
- **Human Review Band:** strictly between reject and approve thresholds (`HUMAN_REVIEW`)

## 4. Key Evaluation Metrics
- **Validation (`n=150`):** ROC-AUC `{selected_meta.get("validation_metrics", {}).get("roc_auc")}`, PR-AUC `{selected_meta.get("validation_metrics", {}).get("pr_auc")}`, Brier `{selected_meta.get("validation_metrics", {}).get("brier_score")}`
- **Held-Out Test (`n={test_eval.get("n_test_samples", 150)}`):** ROC-AUC `{test_cls.get("roc_auc")}`, PR-AUC `{test_cls.get("pr_auc")}`, Brier `{test_cls.get("brier_score")}`, ECE `{test_cls.get("ece")}`
- **Held-Out Test Locked Policy:** Coverage `{test_pol.get("overall_coverage")}`, Human Review Rate `{test_pol.get("human_review_rate")}`, Auto Accuracy `{test_pol.get("auto_decision_accuracy")}`, False Approval Rate `{test_pol.get("false_approval_rate")}`

## 5. Top Global SHAP Drivers
{top_shap_lines or "- Not computed."}

## 6. Known Limitations & Ethical Considerations
{lim_lines}
"""
    card_md_path.write_text(markdown, encoding="utf-8")

    escaped_md = html.escape(markdown)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Model Card — {html.escape(cfg.project.name)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem auto; max-width: 960px; line-height: 1.55; color: #1f2937; padding: 0 1rem; }}
    pre {{ white-space: pre-wrap; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.5rem; font-family: inherit; }}
    .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 0.9rem 1.1rem; margin-bottom: 1.5rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="banner"><strong>Educational Decision-Support Demonstration:</strong> Generated automatically from verified pipeline artifacts.</div>
  <pre>{escaped_md}</pre>
</body>
</html>
"""
    card_html_path.write_text(html_doc, encoding="utf-8")

    logger.info(
        "Generated Model Card (%s, %s, %s) and Dataset/Evaluation reports",
        card_json_path,
        card_md_path,
        card_html_path,
    )
    return {
        "model_card": model_card,
        "paths": {
            "model_card_json": str(card_json_path),
            "model_card_md": str(card_md_path),
            "model_card_html": str(card_html_path),
            "dataset_documentation": str(dataset_doc_path),
            "evaluation_summary": str(eval_summary_path),
        },
    }
