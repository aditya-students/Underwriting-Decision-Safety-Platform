"""Validate raw german.data, save interim/processed artifacts, and generate reports."""

from underwriting.data.loader import run_data_pipeline
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.validate_data")


def main() -> None:
    """Run Phase 2 dataset loading, validation, and quality reporting."""
    df, report, saved_paths = run_data_pipeline()
    logger.info(
        "Validation complete | rows=%d | valid=%s | target=%s",
        len(df),
        report.is_valid,
        report.target_distribution,
    )
    for label, path in saved_paths.items():
        logger.info("Artifact [%s]: %s", label, path)


if __name__ == "__main__":
    main()
