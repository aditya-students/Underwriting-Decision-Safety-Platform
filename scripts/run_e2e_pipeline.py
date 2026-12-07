"""Run the complete end-to-end Underwriting Decision Safety ML pipeline."""

import argparse
from pathlib import Path

from underwriting.calibration.calibrator import run_calibration_pipeline
from underwriting.data.eda import run_eda_pipeline
from underwriting.data.loader import run_data_pipeline
from underwriting.decision.abstention import run_abstention_analysis
from underwriting.decision.cost_policy import run_cost_optimization
from underwriting.explainability.shap_explainer import run_shap_analysis
from underwriting.fairness.diagnostics import run_fairness_diagnostics
from underwriting.features.preprocessing import run_preprocessing_pipeline
from underwriting.models.trainer import run_baseline_training_pipeline
from underwriting.models.tuning import run_hyperparameter_tuning_pipeline
from underwriting.monitoring.drift import create_reference_dataset, run_batch_monitoring
from underwriting.reporting.final_evaluation import evaluate_locked_test_set
from underwriting.reporting.model_card import generate_model_card_and_reports
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.run_e2e_pipeline")


def run_full_pipeline(
    n_iter: int | None = None,
    root_dir: Path | None = None,
    skip_eda: bool = False,
) -> None:
    """Execute all ML lifecycle phases in strict leakage-safe order."""
    logger.info("Step 1/11: Validating raw german.data and saving processed dataset...")
    run_data_pipeline(root_dir=root_dir)

    if not skip_eda:
        logger.info("Step 2/11: Running Exploratory Data Analysis...")
        run_eda_pipeline(root_dir=root_dir)

    logger.info("Step 3/11: Splitting data (70/15/15) and fitting preprocessing pipeline...")
    run_preprocessing_pipeline(include_engineered_features=True, root_dir=root_dir)

    logger.info("Step 4/11: Training and comparing baseline + 5 candidate models...")
    run_baseline_training_pipeline(root_dir=root_dir)

    logger.info("Step 5/11: Tuning models with RandomizedSearchCV (validation selection)...")
    run_hyperparameter_tuning_pipeline(n_iter_override=n_iter, root_dir=root_dir)

    logger.info(
        "Step 6/11: Evaluating probability calibration (uncalibrated, sigmoid, isotonic)..."
    )
    run_calibration_pipeline(root_dir=root_dir)

    logger.info("Step 7/11: Evaluating abstention policies and coverage-quality curves...")
    run_abstention_analysis(root_dir=root_dir)

    logger.info("Step 8/11: Optimizing cost-sensitive thresholds under capacity constraints...")
    run_cost_optimization(root_dir=root_dir)

    logger.info("Step 9/11: Computing SHAP explainability and Fairlearn subgroup diagnostics...")
    run_shap_analysis(root_dir=root_dir)
    run_fairness_diagnostics(root_dir=root_dir)

    logger.info("Step 10/11: Running final locked held-out test evaluation and Model Card...")
    evaluate_locked_test_set(root_dir=root_dir)
    generate_model_card_and_reports(root_dir=root_dir)

    logger.info("Step 11/11: Creating monitoring reference dataset and running drift check...")
    create_reference_dataset(root_dir=root_dir)
    run_batch_monitoring(batch_name="held_out_test_batch", root_dir=root_dir)
    logger.info("End-to-end pipeline completed successfully.")


def main() -> None:
    """CLI entrypoint for end-to-end pipeline execution or CI smoke run."""
    parser = argparse.ArgumentParser(description="Run full end-to-end ML pipeline.")
    parser.add_argument(
        "--n-iter",
        type=int,
        default=None,
        help="Optional RandomizedSearchCV iterations override (e.g. 2 for CI smoke test).",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA chart regeneration during fast smoke runs.",
    )
    args = parser.parse_args()
    run_full_pipeline(n_iter=args.n_iter, skip_eda=args.skip_eda)


if __name__ == "__main__":
    main()
