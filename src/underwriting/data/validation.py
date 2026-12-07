"""Dataset validation, cleaning, and data-quality reporting."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from underwriting.data.schema import (
    CATEGORICAL_COLUMN_NAMES,
    CATEGORICAL_FEATURES,
    DATASET_PROVENANCE,
    FEATURE_COLUMN_ORDER,
    NUMERICAL_COLUMN_NAMES,
    NUMERICAL_FEATURES,
    RAW_TARGET_MAPPING,
    TARGET_COLUMN,
)
from underwriting.utils.exceptions import DataValidationError
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


class ValidationIssue(BaseModel):
    """Single validation finding discovered during dataset checks."""

    severity: str
    column: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class DataQualityReport(BaseModel):
    """Structured data-quality and provenance report for German Credit data."""

    dataset_name: str
    provenance: dict[str, Any]
    raw_file_sha256: str | None = None
    generated_at_utc: str
    n_rows: int
    n_columns: int
    feature_columns: list[str]
    target_column: str
    missing_values_total: int
    missing_by_column: dict[str, int]
    duplicate_rows_count: int
    duplicate_feature_rows_count: int
    invalid_numerical_counts: dict[str, int]
    numerical_summary: dict[str, dict[str, float]]
    iqr_outlier_counts: dict[str, int]
    unexpected_categorical_values: dict[str, list[str]]
    target_distribution: dict[str, int]
    target_proportions: dict[str, float]
    is_valid: bool
    issues: list[ValidationIssue]


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Handle missing values safely without fabricating target labels.

    Rows missing the target column are dropped; missing numerical features are
    imputed with column medians and missing categorical features with modes.
    """
    cleaned = df.copy()
    actions: dict[str, int] = {}

    if TARGET_COLUMN in cleaned.columns:
        missing_targets = int(cleaned[TARGET_COLUMN].isna().sum())
        if missing_targets > 0:
            cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
            actions[f"dropped_missing_{TARGET_COLUMN}"] = missing_targets

    for col in NUMERICAL_COLUMN_NAMES:
        if col in cleaned.columns:
            missing_count = int(cleaned[col].isna().sum())
            if missing_count > 0:
                numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
                median_val = float(numeric_series.median())
                cleaned[col] = numeric_series.fillna(median_val)
                actions[f"imputed_median_{col}"] = missing_count

    for col in CATEGORICAL_COLUMN_NAMES:
        if col in cleaned.columns:
            missing_count = int(cleaned[col].isna().sum())
            if missing_count > 0:
                mode_series = cleaned[col].dropna().mode()
                fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
                actions[f"imputed_mode_{col}"] = missing_count

    return cleaned, actions


def _compute_iqr_outliers(series: pd.Series) -> int:
    """Count observations outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    if series.empty:
        return 0
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return 0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def validate_german_credit_dataframe(
    df: pd.DataFrame,
    raw_file_sha256: str | None = None,
    strict: bool = True,
    allow_missing_features: bool = False,
) -> DataQualityReport:
    """Validate schema, types, bounds, categories, duplicates, and target values."""
    issues: list[ValidationIssue] = []
    expected_columns = [*FEATURE_COLUMN_ORDER, TARGET_COLUMN]

    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        issues.append(
            ValidationIssue(
                severity="error",
                message=f"Missing required columns: {missing_cols}",
                details={"missing_columns": missing_cols},
            )
        )
        report = _empty_invalid_report(df, raw_file_sha256, issues)
        if strict:
            raise DataValidationError(f"Missing required columns: {missing_cols}")
        return report

    missing_by_column = {col: int(df[col].isna().sum()) for col in expected_columns}
    missing_total = sum(missing_by_column.values())

    if missing_by_column[TARGET_COLUMN] > 0:
        issues.append(
            ValidationIssue(
                severity="error",
                column=TARGET_COLUMN,
                message="Target column contains missing values.",
                details={"missing_count": missing_by_column[TARGET_COLUMN]},
            )
        )

    for col in FEATURE_COLUMN_ORDER:
        if missing_by_column[col] > 0:
            severity = "warning" if allow_missing_features else "error"
            issues.append(
                ValidationIssue(
                    severity=severity,
                    column=col,
                    message=f"Feature '{col}' contains {missing_by_column[col]} missing value(s).",
                    details={"missing_count": missing_by_column[col]},
                )
            )

    duplicate_rows_count = int(df[expected_columns].duplicated().sum())
    duplicate_feature_rows_count = int(df[list(FEATURE_COLUMN_ORDER)].duplicated().sum())
    if duplicate_rows_count > 0:
        issues.append(
            ValidationIssue(
                severity="warning",
                message=f"Detected {duplicate_rows_count} exact duplicate row(s).",
                details={"duplicate_rows_count": duplicate_rows_count},
            )
        )

    invalid_numerical_counts: dict[str, int] = {}
    numerical_summary: dict[str, dict[str, float]] = {}
    iqr_outlier_counts: dict[str, int] = {}

    for col in NUMERICAL_COLUMN_NAMES:
        spec = NUMERICAL_FEATURES[col]
        coerced = pd.to_numeric(df[col], errors="coerce")
        non_numeric_mask = coerced.isna() & df[col].notna()
        valid_num = coerced.dropna()
        out_of_bounds_mask = (coerced < spec.min_value) | (coerced > spec.max_value)
        invalid_count = int((non_numeric_mask | out_of_bounds_mask.fillna(False)).sum())
        invalid_numerical_counts[col] = invalid_count

        if invalid_count > 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=(
                        f"Numerical column '{col}' has {invalid_count} invalid or "
                        f"out-of-bounds value(s) outside [{spec.min_value}, {spec.max_value}]."
                    ),
                    details={
                        "invalid_count": invalid_count,
                        "min_allowed": spec.min_value,
                        "max_allowed": spec.max_value,
                    },
                )
            )

        if not valid_num.empty:
            numerical_summary[col] = {
                "min": float(valid_num.min()),
                "max": float(valid_num.max()),
                "mean": round(float(valid_num.mean()), 4),
                "median": float(valid_num.median()),
                "std": round(float(valid_num.std(ddof=1)) if len(valid_num) > 1 else 0.0, 4),
            }
            iqr_count = _compute_iqr_outliers(valid_num)
            iqr_outlier_counts[col] = iqr_count
            if iqr_count > 0:
                issues.append(
                    ValidationIssue(
                        severity="info",
                        column=col,
                        message=f"Numerical column '{col}' has {iqr_count} Tukey IQR outlier(s).",
                        details={"iqr_outlier_count": iqr_count},
                    )
                )

    unexpected_categorical_values: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLUMN_NAMES:
        spec_cat = CATEGORICAL_FEATURES[col]
        observed = {str(val) for val in df[col].dropna().unique()}
        unexpected = sorted(observed - set(spec_cat.allowed_codes.keys()))
        unexpected_categorical_values[col] = unexpected
        if unexpected:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=f"Unexpected categorical value(s) in '{col}': {unexpected}",
                    details={"unexpected_values": unexpected},
                )
            )
        absent_documented = sorted(set(spec_cat.allowed_codes.keys()) - observed)
        if absent_documented:
            issues.append(
                ValidationIssue(
                    severity="info",
                    column=col,
                    message=(
                        f"Documented code(s) for '{col}' not observed in data: {absent_documented}"
                    ),
                    details={"absent_documented_codes": absent_documented},
                )
            )

    allowed_targets = set(RAW_TARGET_MAPPING.values())
    observed_targets = {str(val) for val in df[TARGET_COLUMN].dropna().unique()}
    unexpected_targets = sorted(observed_targets - allowed_targets)
    if unexpected_targets:
        issues.append(
            ValidationIssue(
                severity="error",
                column=TARGET_COLUMN,
                message=f"Unexpected target value(s): {unexpected_targets}",
                details={"unexpected_targets": unexpected_targets},
            )
        )

    target_counts_raw = df[TARGET_COLUMN].value_counts().to_dict()
    target_distribution = {str(k): int(v) for k, v in target_counts_raw.items()}
    total_non_null_targets = sum(target_distribution.values())
    target_proportions = (
        {k: round(v / total_non_null_targets, 4) for k, v in target_distribution.items()}
        if total_non_null_targets > 0
        else {}
    )

    is_valid = not any(issue.severity == "error" for issue in issues)
    report = DataQualityReport(
        dataset_name=str(DATASET_PROVENANCE["title"]),
        provenance=DATASET_PROVENANCE,
        raw_file_sha256=raw_file_sha256,
        generated_at_utc=datetime.now(UTC).isoformat(),
        n_rows=int(len(df)),
        n_columns=int(len(df.columns)),
        feature_columns=list(FEATURE_COLUMN_ORDER),
        target_column=TARGET_COLUMN,
        missing_values_total=missing_total,
        missing_by_column=missing_by_column,
        duplicate_rows_count=duplicate_rows_count,
        duplicate_feature_rows_count=duplicate_feature_rows_count,
        invalid_numerical_counts=invalid_numerical_counts,
        numerical_summary=numerical_summary,
        iqr_outlier_counts=iqr_outlier_counts,
        unexpected_categorical_values=unexpected_categorical_values,
        target_distribution=target_distribution,
        target_proportions=target_proportions,
        is_valid=is_valid,
        issues=issues,
    )

    if strict and not is_valid:
        error_msgs = [issue.message for issue in issues if issue.severity == "error"]
        raise DataValidationError("; ".join(error_msgs))

    logger.info(
        "Data validation completed | rows=%d | valid=%s | errors=%d | warnings=%d",
        report.n_rows,
        report.is_valid,
        sum(1 for i in issues if i.severity == "error"),
        sum(1 for i in issues if i.severity == "warning"),
    )
    return report


def _empty_invalid_report(
    df: pd.DataFrame,
    raw_file_sha256: str | None,
    issues: list[ValidationIssue],
) -> DataQualityReport:
    """Create a fallback DataQualityReport when required columns are missing."""
    return DataQualityReport(
        dataset_name=str(DATASET_PROVENANCE["title"]),
        provenance=DATASET_PROVENANCE,
        raw_file_sha256=raw_file_sha256,
        generated_at_utc=datetime.now(UTC).isoformat(),
        n_rows=int(len(df)),
        n_columns=int(len(df.columns)),
        feature_columns=list(FEATURE_COLUMN_ORDER),
        target_column=TARGET_COLUMN,
        missing_values_total=int(df.isna().sum().sum()),
        missing_by_column={str(col): int(df[col].isna().sum()) for col in df.columns},
        duplicate_rows_count=0,
        duplicate_feature_rows_count=0,
        invalid_numerical_counts={},
        numerical_summary={},
        iqr_outlier_counts={},
        unexpected_categorical_values={},
        target_distribution={},
        target_proportions={},
        is_valid=False,
        issues=issues,
    )


def generate_data_quality_reports(
    report: DataQualityReport,
    reports_dir: Path,
) -> tuple[Path, Path]:
    """Save machine-readable JSON and human-readable Markdown data-quality reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "data_quality_report.json"
    md_path = reports_dir / "data_quality_report.md"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    limitations = report.provenance.get("limitations_and_biases", [])
    limitation_lines = "\n".join(f"- {item}" for item in limitations)
    issue_lines = "\n".join(
        f"- **[{issue.severity.upper()}]** ({issue.column or 'dataset'}): {issue.message}"
        for issue in report.issues
    )
    num_rows = "\n".join(
        f"| `{col}` | {stats['min']} | {stats['max']} | {stats['mean']} | {stats['median']} | "
        f"{stats['std']} | {report.iqr_outlier_counts.get(col, 0)} | "
        f"{report.invalid_numerical_counts.get(col, 0)} |"
        for col, stats in report.numerical_summary.items()
    )

    markdown = f"""# Data Quality & Provenance Report

> **Disclaimer:** {report.provenance.get("intended_use")}

## 1. Provenance & Attribution
- **Dataset:** {report.dataset_name}
- **Source:** {report.provenance.get("source")} ([UCI Dataset #{report.provenance.get("uci_dataset_id")}]({report.provenance.get("url")}))
- **Donor:** {report.provenance.get("donor")}
- **License:** {report.provenance.get("license")}
- **Raw File SHA-256:** `{report.raw_file_sha256 or "not_computed"}`
- **Generated (UTC):** `{report.generated_at_utc}`

## 2. Dataset Summary
- **Validation Status:** `{"PASSED" if report.is_valid else "FAILED"}`
- **Shape:** `{report.n_rows}` rows x `{report.n_columns}` columns (`20` features + `credit_risk`)
- **Total Missing Values:** `{report.missing_values_total}`
- **Exact Duplicate Rows:** `{report.duplicate_rows_count}`
- **Duplicate Feature-Only Rows:** `{report.duplicate_feature_rows_count}`

## 3. Target Distribution (`{report.target_column}`)
- Mapping: `1 -> good` (positive class `1`), `2 -> bad` (negative class `0`)
- Counts: `{report.target_distribution}`
- Proportions: `{report.target_proportions}`

## 4. Numerical Features & Outlier Summary
| Feature | Min | Max | Mean | Median | Std | IQR Outliers | Invalid Values |
|---|---:|---:|---:|---:|---:|---:|---:|
{num_rows}

## 5. Validation Findings
{issue_lines or "- No issues recorded."}

## 6. Known Biases & Limitations
{limitation_lines}
"""
    md_path.write_text(markdown, encoding="utf-8")
    logger.info("Saved data quality reports to %s and %s", json_path, md_path)
    return json_path, md_path
