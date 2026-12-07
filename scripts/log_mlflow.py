"""Log tuned candidates, calibration, and locked evaluation runs to MLflow."""

import argparse

from underwriting.models.mlflow_tracking import log_underwriting_experiments
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.log_mlflow")


def main() -> None:
    """Execute Phase 14 MLflow experiment logging and run comparison export."""
    parser = argparse.ArgumentParser(description="Log underwriting experiments to MLflow.")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI override.",
    )
    args = parser.parse_args()

    runs_df = log_underwriting_experiments(tracking_uri_override=args.tracking_uri)
    logger.info("MLflow tracking export complete | total_runs=%d", len(runs_df))


if __name__ == "__main__":
    main()
