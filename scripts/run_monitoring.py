"""Create reference dataset and run offline Evidently batch drift monitoring."""

import argparse
from pathlib import Path

import pandas as pd

from underwriting.monitoring.drift import create_reference_dataset, run_batch_monitoring
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.run_monitoring")


def main() -> None:
    """Execute Phase 14 offline batch drift and labeled-performance monitoring."""
    parser = argparse.ArgumentParser(
        description="Run offline batch drift monitoring with Evidently."
    )
    parser.add_argument(
        "--batch-path",
        type=Path,
        default=None,
        help="Optional parquet/csv batch path; defaults to frozen test split.",
    )
    parser.add_argument(
        "--batch-name",
        type=str,
        default="held_out_test_batch",
        help="Human-readable label for the monitored batch.",
    )
    args = parser.parse_args()

    create_reference_dataset()
    batch_df = None
    if args.batch_path is not None:
        if args.batch_path.suffix == ".parquet":
            batch_df = pd.read_parquet(args.batch_path)
        else:
            batch_df = pd.read_csv(args.batch_path)

    payload = run_batch_monitoring(current_df=batch_df, batch_name=args.batch_name)
    logger.info(
        "Monitoring complete | batch=%s | dataset_drift=%s | pred_drift=%s | drifted_cols=%d",
        payload["batch_name"],
        payload["dataset_drift_detected"],
        payload["prediction_drift_detected"],
        payload["n_drifted_features"],
    )


if __name__ == "__main__":
    main()
