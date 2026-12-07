"""Dataset loader and artifact writer for the UCI Statlog German Credit dataset."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from underwriting.data.schema import (
    BINARY_TARGET_COLUMN,
    BINARY_TARGET_MAPPING,
    CATEGORICAL_COLUMN_NAMES,
    DATASET_PROVENANCE,
    FEATURE_COLUMN_ORDER,
    NUMERICAL_COLUMN_NAMES,
    RAW_TARGET_MAPPING,
    TARGET_COLUMN,
    assert_no_target_leakage,
)
from underwriting.data.validation import (
    DataQualityReport,
    generate_data_quality_reports,
    handle_missing_values,
    validate_german_credit_dataframe,
)
from underwriting.utils.config import AppConfig, get_project_root, load_app_config
from underwriting.utils.exceptions import DataValidationError
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

RAW_COLUMN_COUNT = len(FEATURE_COLUMN_ORDER) + 1


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 checksum for an input file without modifying it."""
    if not path.is_file():
        raise DataValidationError(f"Cannot compute checksum; file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_german_credit(raw_path: Path | None = None) -> pd.DataFrame:
    """Load the original whitespace-separated german.data file without modifying it.

    Assigns the 20 original feature names, validates raw target values in {1, 2},
    and maps 1 -> 'good' and 2 -> 'bad' in the ``credit_risk`` column.
    """
    app_cfg = load_app_config()
    target_path = raw_path or (get_project_root() / app_cfg.paths.raw_data_file)

    if not target_path.is_file():
        raise DataValidationError(
            f"Raw dataset file not found at {target_path}. "
            "Run 'python scripts/download_data.py' or place german.data manually."
        )

    raw_df = pd.read_csv(
        target_path,
        sep=r"\s+",
        header=None,
        na_values=["?", "NA", "NaN", ""],
        keep_default_na=True,
    )

    if raw_df.shape[1] != RAW_COLUMN_COUNT:
        raise DataValidationError(
            f"Expected {RAW_COLUMN_COUNT} columns in {target_path}, found {raw_df.shape[1]}."
        )

    column_names = [*FEATURE_COLUMN_ORDER, "raw_credit_risk"]
    raw_df.columns = column_names

    if raw_df["raw_credit_risk"].isna().any():
        raise DataValidationError("Raw target column contains missing values.")

    numeric_target = pd.to_numeric(raw_df["raw_credit_risk"], errors="coerce")
    if numeric_target.isna().any():
        raise DataValidationError("Raw target column contains non-numeric values.")

    unique_raw_targets = set(numeric_target.astype(int).unique())
    expected_raw_targets = set(RAW_TARGET_MAPPING.keys())
    if not unique_raw_targets.issubset(expected_raw_targets):
        unexpected = sorted(unique_raw_targets - expected_raw_targets)
        raise DataValidationError(
            f"Unexpected raw target values {unexpected}; expected subset of {sorted(expected_raw_targets)}."
        )

    df = raw_df.drop(columns=["raw_credit_risk"]).copy()
    df[TARGET_COLUMN] = numeric_target.astype(int).map(RAW_TARGET_MAPPING)

    for col in NUMERICAL_COLUMN_NAMES:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.isna().any() and not df[col].isna().any():
            raise DataValidationError(f"Numerical column '{col}' contains non-numeric entries.")
        if not coerced.isna().any():
            df[col] = coerced.astype("int64")
        else:
            df[col] = coerced.astype("float64")

    for col in CATEGORICAL_COLUMN_NAMES:
        non_null_mask = df[col].notna()
        df.loc[non_null_mask, col] = df.loc[non_null_mask, col].astype(str).str.strip()

    logger.info(
        "Loaded raw German Credit data | rows=%d | cols=%d | source=%s",
        len(df),
        len(df.columns),
        target_path.name,
    )
    return df


def add_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``credit_risk_binary`` (good=1, bad=0)."""
    if TARGET_COLUMN not in df.columns:
        raise DataValidationError(f"Missing target column '{TARGET_COLUMN}'.")

    observed = set(df[TARGET_COLUMN].dropna().unique())
    if not observed.issubset(set(BINARY_TARGET_MAPPING.keys())):
        raise DataValidationError(
            f"Invalid values in '{TARGET_COLUMN}': {sorted(observed - set(BINARY_TARGET_MAPPING))}"
        )

    result = df.copy()
    result[BINARY_TARGET_COLUMN] = result[TARGET_COLUMN].map(BINARY_TARGET_MAPPING).astype("int64")
    return result


def split_features_and_target(
    df: pd.DataFrame,
    binary: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-safe feature matrix X and target series y."""
    feature_cols = list(FEATURE_COLUMN_ORDER)
    assert_no_target_leakage(feature_cols)

    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise DataValidationError(f"Missing feature column(s): {missing}")

    x_df = df[feature_cols].copy()
    if binary:
        df_with_binary = add_binary_target(df) if BINARY_TARGET_COLUMN not in df.columns else df
        y_series = df_with_binary[BINARY_TARGET_COLUMN].astype("int64").copy()
    else:
        if TARGET_COLUMN not in df.columns:
            raise DataValidationError(f"Missing target column '{TARGET_COLUMN}'.")
        y_series = df[TARGET_COLUMN].copy()

    return x_df, y_series


def save_interim_and_processed(
    raw_df: pd.DataFrame,
    raw_file_sha256: str,
    app_cfg: AppConfig | None = None,
    root_dir: Path | None = None,
) -> dict[str, Path]:
    """Save interim typed copy, processed clean dataset, and provenance JSON."""
    cfg = app_cfg or load_app_config()
    root = root_dir or get_project_root()

    interim_dir = root / cfg.paths.interim_dir
    processed_dir = root / cfg.paths.processed_dir
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    interim_parquet = interim_dir / "german_credit_typed.parquet"
    interim_csv = interim_dir / "german_credit_typed.csv"
    raw_df.to_parquet(interim_parquet, index=False)
    raw_df.to_csv(interim_csv, index=False)

    cleaned_df, cleaning_actions = handle_missing_values(raw_df)
    processed_df = add_binary_target(cleaned_df)

    processed_parquet = processed_dir / "german_credit_clean.parquet"
    processed_csv = processed_dir / "german_credit_clean.csv"
    processed_df.to_parquet(processed_parquet, index=False)
    processed_df.to_csv(processed_csv, index=False)

    provenance_payload: dict[str, Any] = {
        **DATASET_PROVENANCE,
        "raw_file_sha256": raw_file_sha256,
        "processed_at_utc": datetime.now(UTC).isoformat(),
        "processed_rows": int(len(processed_df)),
        "processed_columns": list(processed_df.columns),
        "cleaning_actions": cleaning_actions,
    }
    provenance_path = processed_dir / "dataset_provenance.json"
    provenance_path.write_text(json.dumps(provenance_payload, indent=2), encoding="utf-8")

    logger.info(
        "Saved interim (%s) and processed (%s) datasets",
        interim_parquet,
        processed_parquet,
    )
    return {
        "interim_parquet": interim_parquet,
        "interim_csv": interim_csv,
        "processed_parquet": processed_parquet,
        "processed_csv": processed_csv,
        "provenance_json": provenance_path,
    }


def load_processed_german_credit(processed_path: Path | None = None) -> pd.DataFrame:
    """Load the validated processed dataset from data/processed/german_credit_clean.parquet."""
    cfg = load_app_config()
    target = processed_path or (
        get_project_root() / cfg.paths.processed_dir / "german_credit_clean.parquet"
    )
    if not target.is_file():
        raise DataValidationError(
            f"Processed dataset not found at {target}. Run 'python scripts/validate_data.py' first."
        )
    return pd.read_parquet(target)


def run_data_pipeline(
    raw_path: Path | None = None,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, DataQualityReport, dict[str, Path]]:
    """Load raw german.data, validate schema/values, save processed files and reports."""
    cfg = load_app_config()
    root = root_dir or get_project_root()
    resolved_raw = raw_path or (root / cfg.paths.raw_data_file)

    sha256 = compute_file_sha256(resolved_raw)
    df = load_raw_german_credit(resolved_raw)
    report = validate_german_credit_dataframe(df, raw_file_sha256=sha256, strict=True)
    saved_paths = save_interim_and_processed(
        raw_df=df,
        raw_file_sha256=sha256,
        app_cfg=cfg,
        root_dir=root,
    )
    json_report, md_report = generate_data_quality_reports(
        report=report,
        reports_dir=root / cfg.paths.reports_dir,
    )
    saved_paths["quality_report_json"] = json_report
    saved_paths["quality_report_md"] = md_report
    return df, report, saved_paths
