"""Stratified train/validation/test splitting with strict leakage prevention."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from underwriting.data.loader import split_features_and_target
from underwriting.data.schema import (
    BINARY_TARGET_COLUMN,
    FEATURE_COLUMN_ORDER,
    TARGET_COLUMN,
    assert_no_target_leakage,
)
from underwriting.utils.config import get_project_root, load_app_config
from underwriting.utils.exceptions import DataValidationError
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding stratified train, validation, and test DataFrames."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    random_seed: int
    metadata: dict[str, Any]


def create_stratified_splits(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_seed: int = 42,
    stratify: bool = True,
) -> DatasetSplits:
    """Split dataset into stratified train (70%), validation (15%), and test (15%).

    Note: UCI Statlog German Credit has no timestamp or chronological ordering column.
    Timestamps are never fabricated, so stratified random splitting with a fixed
    seed is used.
    """
    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise DataValidationError("Split proportions must sum to 1.0.")

    assert_no_target_leakage(list(FEATURE_COLUMN_ORDER))
    if TARGET_COLUMN not in df.columns:
        raise DataValidationError(f"Missing target column '{TARGET_COLUMN}'.")

    strat_labels = df[TARGET_COLUMN] if stratify else None
    train_df, temp_df = train_test_split(
        df,
        train_size=train_size,
        random_state=random_seed,
        stratify=strat_labels,
    )

    relative_test_size = test_size / (val_size + test_size)
    temp_strat = temp_df[TARGET_COLUMN] if stratify else None
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        random_state=random_seed,
        stratify=temp_strat,
    )

    train_idx = set(train_df.index)
    val_idx = set(val_df.index)
    test_idx = set(test_df.index)
    if (train_idx & val_idx) or (train_idx & test_idx) or (val_idx & test_idx):
        raise DataValidationError("Data split overlap detected across train/val/test sets.")

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "random_seed": random_seed,
        "stratified": stratify,
        "temporal_column_available": False,
        "temporal_split_note": (
            "UCI Statlog German Credit contains no timestamps; synthetic timestamps are not created."
        ),
        "proportions": {
            "train": train_size,
            "val": val_size,
            "test": test_size,
        },
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "target_distribution": {
            "train": {str(k): int(v) for k, v in train_df[TARGET_COLUMN].value_counts().items()},
            "val": {str(k): int(v) for k, v in val_df[TARGET_COLUMN].value_counts().items()},
            "test": {str(k): int(v) for k, v in test_df[TARGET_COLUMN].value_counts().items()},
        },
    }
    logger.info(
        "Created stratified splits | train=%d | val=%d | test=%d | seed=%d",
        len(train_df),
        len(val_df),
        len(test_df),
        random_seed,
    )
    return DatasetSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        random_seed=random_seed,
        metadata=metadata,
    )


def save_splits(splits: DatasetSplits, splits_dir: Path | None = None) -> dict[str, Path]:
    """Persist train, validation, and test parquet files and split metadata."""
    cfg = load_app_config()
    target_dir = splits_dir or (get_project_root() / cfg.paths.processed_dir / "splits")
    target_dir.mkdir(parents=True, exist_ok=True)

    train_path = target_dir / "train.parquet"
    val_path = target_dir / "val.parquet"
    test_path = target_dir / "test.parquet"
    meta_path = target_dir / "split_metadata.json"

    splits.train_df.to_parquet(train_path, index=False)
    splits.val_df.to_parquet(val_path, index=False)
    splits.test_df.to_parquet(test_path, index=False)
    meta_path.write_text(json.dumps(splits.metadata, indent=2), encoding="utf-8")

    return {
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "metadata": meta_path,
    }


def load_splits(splits_dir: Path | None = None) -> DatasetSplits:
    """Load persisted train, validation, and test splits."""
    cfg = load_app_config()
    target_dir = splits_dir or (get_project_root() / cfg.paths.processed_dir / "splits")

    train_path = target_dir / "train.parquet"
    val_path = target_dir / "val.parquet"
    test_path = target_dir / "test.parquet"
    meta_path = target_dir / "split_metadata.json"

    for path in (train_path, val_path, test_path, meta_path):
        if not path.is_file():
            raise DataValidationError(
                f"Split artifact not found: {path}. Run 'python scripts/prepare_features.py' first."
            )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return DatasetSplits(
        train_df=pd.read_parquet(train_path),
        val_df=pd.read_parquet(val_path),
        test_df=pd.read_parquet(test_path),
        random_seed=int(metadata["random_seed"]),
        metadata=metadata,
    )


def extract_split_xy(
    splits: DatasetSplits,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Return leakage-free (X_train, y_train, X_val, y_val, X_test, y_test)."""
    x_train, y_train = split_features_and_target(splits.train_df, binary=True)
    x_val, y_val = split_features_and_target(splits.val_df, binary=True)
    x_test, y_test = split_features_and_target(splits.test_df, binary=True)

    for df_x in (x_train, x_val, x_test):
        assert TARGET_COLUMN not in df_x.columns
        assert BINARY_TARGET_COLUMN not in df_x.columns

    return x_train, y_train, x_val, y_val, x_test, y_test
