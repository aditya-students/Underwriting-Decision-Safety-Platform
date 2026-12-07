"""Tests for Phase 4 stratified splitting, feature engineering, and preprocessing."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from underwriting.data.loader import load_processed_german_credit, split_features_and_target
from underwriting.data.schema import (
    BINARY_TARGET_COLUMN,
    FEATURE_COLUMN_ORDER,
    TARGET_COLUMN,
)
from underwriting.features.engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    DomainFeatureEngineer,
    derive_age_group,
)
from underwriting.features.preprocessing import (
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    run_preprocessing_pipeline,
    transform_to_dataframe,
)
from underwriting.features.splitting import (
    create_stratified_splits,
    extract_split_xy,
    load_splits,
    save_splits,
)
from underwriting.utils.exceptions import DataValidationError


def test_stratified_splits_proportions_and_reproducibility() -> None:
    """Splits must follow 70/15/15 stratified ratios, zero overlap, and deterministic seed."""
    df = load_processed_german_credit()
    splits_a = create_stratified_splits(df, random_seed=42)
    splits_b = create_stratified_splits(df, random_seed=42)

    assert len(splits_a.train_df) == 700
    assert len(splits_a.val_df) == 150
    assert len(splits_a.test_df) == 150

    assert splits_a.train_df.equals(splits_b.train_df)
    assert splits_a.val_df.equals(splits_b.val_df)
    assert splits_a.test_df.equals(splits_b.test_df)

    for subset in (splits_a.train_df, splits_a.val_df, splits_a.test_df):
        good_ratio = float((subset[TARGET_COLUMN] == "good").mean())
        assert pytest.approx(0.70, abs=0.01) == good_ratio

    assert splits_a.metadata["temporal_column_available"] is False


def test_split_rejects_invalid_proportions() -> None:
    """Split ratios not summing to 1.0 must raise DataValidationError."""
    df = load_processed_german_credit()
    with pytest.raises(DataValidationError, match="sum to 1.0"):
        create_stratified_splits(df, train_size=0.70, val_size=0.20, test_size=0.20)


def test_extract_split_xy_excludes_target_columns() -> None:
    """Extracted X matrices must exclude all target/leakage columns."""
    df = load_processed_german_credit()
    splits = create_stratified_splits(df, random_seed=42)
    x_train, y_train, x_val, y_val, x_test, y_test = extract_split_xy(splits)

    for x_part in (x_train, x_val, x_test):
        assert list(x_part.columns) == list(FEATURE_COLUMN_ORDER)
        assert TARGET_COLUMN not in x_part.columns
        assert BINARY_TARGET_COLUMN not in x_part.columns

    assert len(y_train) == 700
    assert len(y_val) == 150
    assert len(y_test) == 150


def test_domain_feature_engineer_and_age_groups() -> None:
    """Verify engineered ratios, NaN preservation, disabled mode, and age buckets."""
    df = load_processed_german_credit()
    x_df, _ = split_features_and_target(df, binary=True)

    engineer = DomainFeatureEngineer(enabled=True)
    transformed = engineer.fit_transform(x_df)
    for col in ENGINEERED_NUMERICAL_FEATURES:
        assert col in transformed.columns
    assert np.allclose(
        transformed["log_credit_amount"],
        np.log1p(x_df["credit_amount"]),
    )
    assert len(engineer.get_feature_names_out()) == len(FEATURE_COLUMN_ORDER) + len(
        ENGINEERED_NUMERICAL_FEATURES
    )

    # Disabled mode keeps original features only
    disabled = DomainFeatureEngineer(enabled=False)
    unchanged = disabled.fit_transform(x_df)
    assert list(unchanged.columns) == list(FEATURE_COLUMN_ORDER)

    # Synthetic missing value preservation so downstream imputer handles it
    dirty = x_df.iloc[:3].copy()
    dirty.loc[0, "credit_amount"] = np.nan
    dirty.loc[1, "checking_account_status"] = None
    dirty_out = engineer.transform(dirty)
    assert pd.isna(dirty_out.loc[0, "credit_per_month"])
    assert pd.isna(dirty_out.loc[1, "has_checking_account"])

    age_groups = derive_age_group(pd.Series([21, 30, 42, 61]))
    assert list(age_groups) == ["<25", "25-34", "35-49", "50+"]


def test_preprocessing_pipeline_handles_imputation_unseen_categories_and_consistency() -> None:
    """Pipeline must handle NaNs, unseen categories, and single-row vs batch parity."""
    df = load_processed_german_credit()
    splits = create_stratified_splits(df, random_seed=42)
    x_train, _, x_val, _, _, _ = extract_split_xy(splits)

    pipeline = build_preprocessing_pipeline(include_engineered_features=True)
    pipeline.fit(x_train)

    train_df_t = transform_to_dataframe(pipeline, x_train)
    feature_names = get_transformed_feature_names(pipeline)
    assert list(train_df_t.columns) == feature_names
    assert int(train_df_t.isna().sum().sum()) == 0

    # Verify single-row inference equals batch transform
    batch_val_t = transform_to_dataframe(pipeline, x_val)
    single_val_t = transform_to_dataframe(pipeline, x_val.iloc[[0]])
    assert np.allclose(batch_val_t.iloc[[0]].to_numpy(), single_val_t.to_numpy(), atol=1e-12)

    # Verify synthetic missing inputs and unseen categorical code do not crash inference
    synthetic_inf = x_val.iloc[:2].copy()
    synthetic_inf.loc[synthetic_inf.index[0], "credit_amount"] = np.nan
    synthetic_inf.loc[synthetic_inf.index[1], "purpose"] = "UNSEEN_CATEGORY"
    inf_t = transform_to_dataframe(pipeline, synthetic_inf)
    assert inf_t.shape == (2, len(feature_names))
    assert int(inf_t.isna().sum().sum()) == 0


def test_run_preprocessing_pipeline_saves_and_reloads_cleanly(tmp_path: Path) -> None:
    """End-to-end preprocessing artifact generation and joblib round-trip parity."""
    processed_src = load_processed_german_credit()
    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    processed_src.to_parquet(proc_dir / "german_credit_clean.parquet", index=False)

    pipeline, splits, metadata = run_preprocessing_pipeline(
        include_engineered_features=True,
        root_dir=tmp_path,
    )
    assert metadata["n_transformed_features"] == len(get_transformed_feature_names(pipeline))
    assert (tmp_path / "artifacts" / "preprocessor.joblib").is_file()
    assert (tmp_path / "artifacts" / "feature_metadata.json").is_file()

    reloaded_pipeline = joblib.load(tmp_path / "artifacts" / "preprocessor.joblib")
    reloaded_splits = load_splits(tmp_path / "data" / "processed" / "splits")
    assert len(reloaded_splits.test_df) == len(splits.test_df)

    _, _, _, _, x_test, _ = extract_split_xy(reloaded_splits)
    arr_orig = transform_to_dataframe(pipeline, x_test).to_numpy()
    arr_reload = transform_to_dataframe(reloaded_pipeline, x_test).to_numpy()
    assert np.allclose(arr_orig, arr_reload, atol=1e-12)


def test_save_and_load_splits_missing_error(tmp_path: Path) -> None:
    """Loading splits from an empty directory must raise DataValidationError."""
    with pytest.raises(DataValidationError, match="Split artifact not found"):
        load_splits(tmp_path / "nonexistent_splits")

    df = load_processed_german_credit()
    splits = create_stratified_splits(df, random_seed=42)
    paths = save_splits(splits, tmp_path / "splits")
    assert all(p.is_file() for p in paths.values())
