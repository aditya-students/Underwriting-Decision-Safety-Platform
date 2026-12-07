"""Tests for Phase 2 dataset loading, schema validation, cleaning, and provenance."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from underwriting.data.loader import (
    add_binary_target,
    compute_file_sha256,
    load_raw_german_credit,
    run_data_pipeline,
    split_features_and_target,
)
from underwriting.data.schema import (
    BINARY_TARGET_COLUMN,
    CATEGORICAL_COLUMN_NAMES,
    DATASET_PROVENANCE,
    FEATURE_COLUMN_ORDER,
    NUMERICAL_COLUMN_NAMES,
    TARGET_COLUMN,
    assert_no_target_leakage,
    get_human_readable_label,
)
from underwriting.data.validation import (
    handle_missing_values,
    validate_german_credit_dataframe,
)
from underwriting.utils.config import get_project_root
from underwriting.utils.exceptions import DataValidationError


def _make_synthetic_valid_df() -> pd.DataFrame:
    """Create a small synthetic DataFrame matching the German Credit schema for tests."""
    rows = [
        {
            "checking_account_status": "A11",
            "duration_months": 12,
            "credit_history": "A32",
            "purpose": "A43",
            "credit_amount": 1500,
            "savings_account": "A61",
            "employment_duration": "A73",
            "installment_rate_pct": 2,
            "personal_status_sex": "A93",
            "other_debtors_guarantors": "A101",
            "present_residence_since": 2,
            "property": "A121",
            "age_years": 32,
            "other_installment_plans": "A143",
            "housing": "A152",
            "existing_credits_count": 1,
            "job": "A173",
            "dependents_count": 1,
            "telephone": "A192",
            "foreign_worker": "A201",
            "credit_risk": "good",
        },
        {
            "checking_account_status": "A12",
            "duration_months": 36,
            "credit_history": "A34",
            "purpose": "A40",
            "credit_amount": 4200,
            "savings_account": "A65",
            "employment_duration": "A72",
            "installment_rate_pct": 4,
            "personal_status_sex": "A92",
            "other_debtors_guarantors": "A101",
            "present_residence_since": 3,
            "property": "A123",
            "age_years": 25,
            "other_installment_plans": "A141",
            "housing": "A151",
            "existing_credits_count": 2,
            "job": "A172",
            "dependents_count": 1,
            "telephone": "A191",
            "foreign_worker": "A201",
            "credit_risk": "bad",
        },
    ]
    return pd.DataFrame(rows)


def test_load_real_german_credit_dataset() -> None:
    """Verify real data/raw/german.data loads with exact schema and target mapping."""
    df = load_raw_german_credit()

    assert df.shape == (1000, 21)
    assert list(df.columns) == [*FEATURE_COLUMN_ORDER, TARGET_COLUMN]
    assert df[TARGET_COLUMN].value_counts().to_dict() == {"good": 700, "bad": 300}

    for num_col in NUMERICAL_COLUMN_NAMES:
        assert pd.api.types.is_numeric_dtype(df[num_col])
    for cat_col in CATEGORICAL_COLUMN_NAMES:
        assert df[cat_col].dtype == object


def test_validate_real_german_credit_dataset() -> None:
    """Real german.data must pass strict validation with zero nulls and duplicates."""
    raw_path = get_project_root() / "data" / "raw" / "german.data"
    sha256 = compute_file_sha256(raw_path)
    df = load_raw_german_credit(raw_path)

    report = validate_german_credit_dataframe(df, raw_file_sha256=sha256, strict=True)

    assert report.is_valid is True
    assert report.n_rows == 1000
    assert report.n_columns == 21
    assert report.missing_values_total == 0
    assert report.duplicate_rows_count == 0
    assert report.target_distribution == {"good": 700, "bad": 300}
    assert all(count == 0 for count in report.invalid_numerical_counts.values())
    assert all(len(vals) == 0 for vals in report.unexpected_categorical_values.values())
    assert report.provenance["license"] == DATASET_PROVENANCE["license"]


def test_split_features_and_target_prevents_leakage() -> None:
    """Features must match the 20 original columns with binary target good=1, bad=0."""
    df = load_raw_german_credit()
    x_df, y_series = split_features_and_target(df, binary=True)

    assert list(x_df.columns) == list(FEATURE_COLUMN_ORDER)
    assert TARGET_COLUMN not in x_df.columns
    assert BINARY_TARGET_COLUMN not in x_df.columns
    assert y_series.value_counts().to_dict() == {1: 700, 0: 300}


def test_assert_no_target_leakage_blocks_forbidden_columns() -> None:
    """Passing target columns into model features must raise DataValidationError."""
    with pytest.raises(DataValidationError, match="Target leakage detected"):
        assert_no_target_leakage([*FEATURE_COLUMN_ORDER, TARGET_COLUMN])

    with pytest.raises(DataValidationError, match="Target leakage detected"):
        assert_no_target_leakage([*FEATURE_COLUMN_ORDER, BINARY_TARGET_COLUMN])


def test_run_data_pipeline_preserves_raw_and_writes_processed_artifacts(tmp_path: Path) -> None:
    """Pipeline must preserve raw german.data and write interim, processed, and report files."""
    raw_src = get_project_root() / "data" / "raw" / "german.data"
    before_sha = compute_file_sha256(raw_src)

    df, report, saved_paths = run_data_pipeline(raw_path=raw_src, root_dir=tmp_path)

    after_sha = compute_file_sha256(raw_src)
    assert before_sha == after_sha
    assert report.is_valid is True
    assert len(df) == 1000

    for path in saved_paths.values():
        assert path.is_file()

    processed_df = pd.read_parquet(saved_paths["processed_parquet"])
    assert BINARY_TARGET_COLUMN in processed_df.columns
    assert processed_df.shape == (1000, 22)

    provenance = json.loads(saved_paths["provenance_json"].read_text(encoding="utf-8"))
    assert provenance["raw_file_sha256"] == before_sha
    assert provenance["uci_dataset_id"] == 144

    md_text = saved_paths["quality_report_md"].read_text(encoding="utf-8")
    assert "Statlog (German Credit Data)" in md_text
    assert "Known Biases & Limitations" in md_text


def test_loader_rejects_wrong_column_count_and_invalid_target(tmp_path: Path) -> None:
    """Synthetic malformed raw files must raise DataValidationError."""
    wrong_cols = tmp_path / "wrong_cols.data"
    wrong_cols.write_text("A11 6 A34\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="Expected 21 columns"):
        load_raw_german_credit(wrong_cols)

    bad_target_tokens = [
        "A11",
        "6",
        "A34",
        "A43",
        "1169",
        "A65",
        "A75",
        "4",
        "A93",
        "A101",
        "4",
        "A121",
        "67",
        "A143",
        "A152",
        "2",
        "A173",
        "1",
        "A192",
        "A201",
        "99",
    ]
    bad_target = tmp_path / "bad_target.data"
    bad_target.write_text(" ".join(bad_target_tokens) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="Unexpected raw target values"):
        load_raw_german_credit(bad_target)


def test_validation_detects_synthetic_invalid_values_and_duplicates() -> None:
    """Synthetic invalid numerical, categorical, and duplicate rows must be detected."""
    synthetic_df = _make_synthetic_valid_df()
    # Add duplicate row + corrupt numerical and categorical values
    corrupt_df = pd.concat([synthetic_df, synthetic_df.iloc[[0]]], ignore_index=True)
    corrupt_df.loc[0, "credit_amount"] = -500
    corrupt_df.loc[1, "age_years"] = 14
    corrupt_df.loc[0, "purpose"] = "A999"

    report = validate_german_credit_dataframe(corrupt_df, strict=False)
    assert report.is_valid is False
    assert report.invalid_numerical_counts["credit_amount"] == 1
    assert report.invalid_numerical_counts["age_years"] == 1
    assert report.unexpected_categorical_values["purpose"] == ["A999"]

    with pytest.raises(DataValidationError):
        validate_german_credit_dataframe(corrupt_df, strict=True)

    # Pure duplicate check on valid synthetic rows
    dup_df = pd.concat([synthetic_df, synthetic_df.iloc[[0]]], ignore_index=True)
    dup_report = validate_german_credit_dataframe(dup_df, strict=True)
    assert dup_report.duplicate_rows_count == 1


def test_handle_missing_values_drops_missing_target_and_imputes_features() -> None:
    """Synthetic missing-value handling must drop null targets and impute features."""
    synthetic_df = _make_synthetic_valid_df()
    extra_row = synthetic_df.iloc[[0]].copy()
    extra_row[TARGET_COLUMN] = None
    dirty_df = pd.concat([synthetic_df, extra_row], ignore_index=True)
    dirty_df.loc[0, "duration_months"] = None
    dirty_df.loc[1, "purpose"] = None

    cleaned, actions = handle_missing_values(dirty_df)

    assert len(cleaned) == 2
    assert int(cleaned.isna().sum().sum()) == 0
    assert actions[f"dropped_missing_{TARGET_COLUMN}"] == 1
    assert actions["imputed_median_duration_months"] == 1
    assert actions["imputed_mode_purpose"] == 1


def test_add_binary_target_and_human_readable_label() -> None:
    """Verify binary mapping helper and human-readable categorical decoder."""
    synthetic_df = _make_synthetic_valid_df()
    with_bin = add_binary_target(synthetic_df)
    assert list(with_bin[BINARY_TARGET_COLUMN]) == [1, 0]

    assert get_human_readable_label("foreign_worker", "A201") == "yes"
    assert get_human_readable_label("unknown_col", "X") == "X"


def test_download_script_preserves_existing_files(tmp_path: Path) -> None:
    """ensure_raw_dataset must never overwrite existing files when force=False."""
    scripts_dir = str(get_project_root() / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from download_data import ensure_raw_dataset  # noqa: PLC0415

    (tmp_path / "german.data").write_text("existing-data", encoding="utf-8")
    (tmp_path / "german.doc").write_text("existing-doc", encoding="utf-8")

    saved = ensure_raw_dataset(raw_dir=tmp_path, force=False)
    assert saved["german.data"].read_text(encoding="utf-8") == "existing-data"
    assert saved["german.doc"].read_text(encoding="utf-8") == "existing-doc"
