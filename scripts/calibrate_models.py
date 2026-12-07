"""Calibrate selected model (uncalibrated, sigmoid, isotonic) and evaluate reliability."""

from underwriting.calibration.calibrator import run_calibration_pipeline
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.calibrate_models")


def main() -> None:
    """Execute Phase 7 probability calibration and reliability diagnostics."""
    summary_df, _, metadata = run_calibration_pipeline()
    best_method = metadata["selected_calibration_method"]
    best_row = summary_df[summary_df["method"] == best_method].iloc[0]
    logger.info(
        "Calibration complete | base=%s | selected=%s | val_brier=%.4f | val_ece=%.4f",
        metadata["base_model_name"],
        best_method,
        best_row["val_brier_score"],
        best_row["val_ece"],
    )


if __name__ == "__main__":
    main()
