"""Evaluate Phase 8 abstention policies and coverage-quality trade-offs on validation set."""

from underwriting.decision.abstention import run_abstention_analysis
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.evaluate_abstention")


def main() -> None:
    """Execute Phase 8 abstention policy analysis on calibrated validation predictions."""
    policy_df, curve_df, summary = run_abstention_analysis()
    logger.info(
        "Abstention evaluation complete | policies=%d | curve_points=%d | test_untouched=%s",
        len(policy_df),
        len(curve_df),
        summary["test_set_untouched"],
    )


if __name__ == "__main__":
    main()
