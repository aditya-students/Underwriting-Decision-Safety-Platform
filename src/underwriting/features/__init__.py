"""Preprocessing pipelines, stratified splitting, and feature engineering."""

from underwriting.features.engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    DomainFeatureEngineer,
    derive_age_group,
    get_preprocessing_feature_lists,
)
from underwriting.features.preprocessing import (
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    run_preprocessing_pipeline,
    transform_to_dataframe,
)
from underwriting.features.splitting import (
    DatasetSplits,
    create_stratified_splits,
    extract_split_xy,
    load_splits,
    save_splits,
)

__all__ = [
    "ENGINEERED_NUMERICAL_FEATURES",
    "DatasetSplits",
    "DomainFeatureEngineer",
    "build_preprocessing_pipeline",
    "create_stratified_splits",
    "derive_age_group",
    "extract_split_xy",
    "get_preprocessing_feature_lists",
    "get_transformed_feature_names",
    "load_splits",
    "run_preprocessing_pipeline",
    "save_splits",
    "transform_to_dataframe",
]
