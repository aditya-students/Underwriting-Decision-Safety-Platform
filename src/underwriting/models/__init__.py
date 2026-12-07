"""Model training, candidate registry, tuning, MLflow tracking, and comparison."""

from underwriting.models.mlflow_tracking import (
    compare_mlflow_experiments,
    log_underwriting_experiments,
    resolve_tracking_uri,
)
from underwriting.models.registry import (
    build_candidate_estimators,
    wrap_estimator_in_pipeline,
)
from underwriting.models.trainer import (
    cross_validate_pipeline,
    run_baseline_training_pipeline,
    train_and_compare_models,
)
from underwriting.models.tuning import (
    get_search_spaces,
    run_hyperparameter_tuning_pipeline,
    tune_and_compare_models,
)

__all__ = [
    "build_candidate_estimators",
    "compare_mlflow_experiments",
    "cross_validate_pipeline",
    "get_search_spaces",
    "log_underwriting_experiments",
    "resolve_tracking_uri",
    "run_baseline_training_pipeline",
    "run_hyperparameter_tuning_pipeline",
    "train_and_compare_models",
    "tune_and_compare_models",
    "wrap_estimator_in_pipeline",
]
