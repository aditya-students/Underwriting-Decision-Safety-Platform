"""Train and compare baseline + candidate credit-risk models on train/validation splits."""

from underwriting.models.trainer import run_baseline_training_pipeline
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.train")


def main() -> None:
    """Execute Phase 5 model training and validation comparison."""
    comparison_df, _, summary = run_baseline_training_pipeline()
    logger.info(
        "Training complete | models=%d | best_val_model=%s | test_set_untouched=%s",
        len(comparison_df),
        summary["best_validation_model_by_roc_auc"],
        summary["test_set_untouched"],
    )


if __name__ == "__main__":
    main()
