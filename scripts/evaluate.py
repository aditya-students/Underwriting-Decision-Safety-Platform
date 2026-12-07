"""Run final locked evaluation on the held-out test set without tuning."""

from underwriting.reporting.final_evaluation import evaluate_locked_test_set
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.evaluate")


def main() -> None:
    """Execute Phase 11 locked test evaluation on frozen model and thresholds."""
    policy_df, payload = evaluate_locked_test_set()
    test_cls = payload["test_classification_metrics"]
    logger.info(
        "Locked test evaluation complete | policies=%d | test_auc=%.4f | test_brier=%.4f | test_ece=%.4f",
        len(policy_df),
        test_cls["roc_auc"],
        test_cls["brier_score"],
        test_cls["ece"],
    )


if __name__ == "__main__":
    main()
