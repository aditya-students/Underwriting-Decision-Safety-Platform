"""Reusable Scikit-learn preprocessing pipelines for training and inference."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from underwriting.data.loader import load_processed_german_credit
from underwriting.data.schema import FEATURE_COLUMN_ORDER, assert_no_target_leakage
from underwriting.features.engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    DomainFeatureEngineer,
    get_preprocessing_feature_lists,
)
from underwriting.features.splitting import (
    DatasetSplits,
    create_stratified_splits,
    extract_split_xy,
    save_splits,
)
from underwriting.utils.config import get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


def build_preprocessing_pipeline(include_engineered_features: bool = True) -> Pipeline:
    """Construct an unfitted Scikit-learn preprocessing pipeline.

    Combines deterministic pre-decision feature engineering with a
    ``ColumnTransformer`` performing:
    - Numerical median imputation + ``StandardScaler``
    - Categorical most-frequent imputation + ``OneHotEncoder(handle_unknown="ignore")``
    """
    numerical_cols, categorical_cols = get_preprocessing_feature_lists(
        include_engineered_features=include_engineered_features
    )

    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", DomainFeatureEngineer(enabled=include_engineered_features)),
            ("preprocessor", column_transformer),
        ]
    )


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Extract ordered feature names from a fitted preprocessing pipeline."""
    column_transformer: ColumnTransformer = fitted_pipeline.named_steps["preprocessor"]
    names = column_transformer.get_feature_names_out()
    return [str(name) for name in names]


def transform_to_dataframe(
    fitted_pipeline: Pipeline,
    x_df: pd.DataFrame,
) -> pd.DataFrame:
    """Transform raw input DataFrame into a labeled, leakage-free feature matrix."""
    assert_no_target_leakage(list(x_df.columns))
    ordered_x = x_df[list(FEATURE_COLUMN_ORDER)]
    transformed = np.asarray(fitted_pipeline.transform(ordered_x), dtype=float)
    feature_names = get_transformed_feature_names(fitted_pipeline)
    return pd.DataFrame(transformed, columns=feature_names, index=x_df.index)


def run_preprocessing_pipeline(
    include_engineered_features: bool = True,
    root_dir: Path | None = None,
) -> tuple[Pipeline, DatasetSplits, dict[str, Any]]:
    """Split processed data (70/15/15), fit preprocessor on train only, and save artifacts."""
    cfg = load_app_config()
    root = root_dir or get_project_root()

    processed_df = load_processed_german_credit(
        root / cfg.paths.processed_dir / "german_credit_clean.parquet"
    )
    splits = create_stratified_splits(
        df=processed_df,
        train_size=cfg.dataset.splits.train_size,
        val_size=cfg.dataset.splits.val_size,
        test_size=cfg.dataset.splits.test_size,
        random_seed=cfg.project.random_seed,
        stratify=cfg.dataset.splits.stratify,
    )
    split_paths = save_splits(
        splits=splits,
        splits_dir=root / cfg.paths.processed_dir / "splits",
    )

    x_train, _, x_val, _, x_test, _ = extract_split_xy(splits)
    preprocessor = build_preprocessing_pipeline(
        include_engineered_features=include_engineered_features
    )
    # Fit strictly on X_train to guarantee zero validation/test data leakage
    preprocessor.fit(x_train)

    x_train_t = transform_to_dataframe(preprocessor, x_train)
    x_val_t = transform_to_dataframe(preprocessor, x_val)
    x_test_t = transform_to_dataframe(preprocessor, x_test)

    artifacts_dir = root / cfg.paths.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    feature_names = get_transformed_feature_names(preprocessor)
    feature_metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "random_seed": cfg.project.random_seed,
        "include_engineered_features": include_engineered_features,
        "raw_input_features": list(FEATURE_COLUMN_ORDER),
        "engineered_features": (
            list(ENGINEERED_NUMERICAL_FEATURES) if include_engineered_features else []
        ),
        "n_transformed_features": len(feature_names),
        "transformed_feature_names": feature_names,
        "split_shapes": {
            "X_train_transformed": list(x_train_t.shape),
            "X_val_transformed": list(x_val_t.shape),
            "X_test_transformed": list(x_test_t.shape),
        },
        "split_paths": {k: str(v) for k, v in split_paths.items()},
        "preprocessor_path": str(preprocessor_path),
    }
    metadata_path = artifacts_dir / "feature_metadata.json"
    metadata_path.write_text(json.dumps(feature_metadata, indent=2), encoding="utf-8")

    logger.info(
        "Preprocessing complete | transformed_features=%d | train=%s | val=%s | test=%s",
        len(feature_names),
        x_train_t.shape,
        x_val_t.shape,
        x_test_t.shape,
    )
    return preprocessor, splits, feature_metadata
