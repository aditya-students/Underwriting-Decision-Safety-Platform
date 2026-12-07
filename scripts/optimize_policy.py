"""Optimize abstention thresholds under hypothetical decision costs and review capacity."""

from underwriting.decision.cost_policy import run_cost_optimization
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.optimize_policy")


def main() -> None:
    """Execute Phase 9 cost-sensitive policy optimization on validation predictions."""
    grid_df, named_df, payload = run_cost_optimization()
    rec = payload["recommended_policy"]
    logger.info(
        "Policy optimization complete | grid_candidates=%d | named=%d | optimal=(%.2f, %.2f) | cost=%.4f",
        len(grid_df),
        len(named_df),
        rec["reject_threshold"],
        rec["approve_threshold"],
        rec["expected_decision_cost"],
    )


if __name__ == "__main__":
    main()
