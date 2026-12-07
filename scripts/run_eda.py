"""Run Phase 3 Exploratory Data Analysis and generate visual reports."""

from underwriting.data.eda import run_eda_pipeline
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.run_eda")


def main() -> None:
    """Execute the EDA pipeline on the processed German Credit dataset."""
    summary, generated_files = run_eda_pipeline()
    logger.info(
        "EDA completed | rows=%d | cols=%d | imbalance_ratio=%.3f | files=%d",
        summary.n_rows,
        summary.n_columns,
        summary.imbalance_ratio_good_to_bad,
        len(generated_files),
    )


if __name__ == "__main__":
    main()
