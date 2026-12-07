"""Tune candidate models via RandomizedSearchCV and select best validation model."""

import argparse

from underwriting.models.tuning import run_hyperparameter_tuning_pipeline
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.tune_models")


def main() -> None:
    """Execute Phase 6 hyperparameter tuning and validation selection."""
    parser = argparse.ArgumentParser(
        description="Run RandomizedSearchCV hyperparameter tuning on training split."
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=None,
        help="Optional override for RandomizedSearchCV iterations per model.",
    )
    args = parser.parse_args()

    comparison_df, _, summary = run_hyperparameter_tuning_pipeline(n_iter_override=args.n_iter)
    selected = summary["selected_model"]
    logger.info(
        "Tuning complete | models=%d | selected=%s | val_auc=%.4f | val_brier=%.4f",
        len(comparison_df),
        selected["model_name"],
        selected["validation_metrics"]["roc_auc"],
        selected["validation_metrics"]["brier_score"],
    )


if __name__ == "__main__":
    main()
