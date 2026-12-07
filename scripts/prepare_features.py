"""Create stratified 70/15/15 splits and fit preprocessing pipeline on train set."""

from underwriting.features.preprocessing import run_preprocessing_pipeline
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.prepare_features")


def main() -> None:
    """Run Phase 4 data splitting and preprocessing pipeline."""
    _, splits, metadata = run_preprocessing_pipeline(include_engineered_features=True)
    logger.info(
        "Feature preparation complete | seed=%d | n_features=%d | counts=%s",
        splits.random_seed,
        metadata["n_transformed_features"],
        splits.metadata["counts"],
    )


if __name__ == "__main__":
    main()
