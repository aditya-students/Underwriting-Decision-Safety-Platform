"""Model factory and pipeline assembly for candidate credit-risk classifiers."""

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from underwriting.features.preprocessing import build_preprocessing_pipeline
from underwriting.utils.config import ModelConfig


def build_candidate_estimators(
    model_cfg: ModelConfig,
    random_seed: int,
) -> dict[str, BaseEstimator]:
    """Instantiate enabled candidate estimators from ``configs/model_config.yaml``."""
    cfg_models = model_cfg.models
    estimators: dict[str, BaseEstimator] = {}

    if cfg_models.get("baseline", {}).get("enabled", True):
        strategy = str(cfg_models.get("baseline", {}).get("strategy", "most_frequent"))
        estimators["majority_baseline"] = DummyClassifier(
            strategy=strategy,
            random_state=random_seed,
        )

    if cfg_models.get("logistic_regression", {}).get("enabled", True):
        lr_cfg: dict[str, Any] = cfg_models.get("logistic_regression", {})
        estimators["logistic_regression"] = LogisticRegression(
            max_iter=int(lr_cfg.get("max_iter", 1000)),
            class_weight=lr_cfg.get("class_weight"),
            random_state=random_seed,
        )

    if cfg_models.get("random_forest", {}).get("enabled", True):
        rf_cfg: dict[str, Any] = cfg_models.get("random_forest", {})
        estimators["random_forest"] = RandomForestClassifier(
            n_estimators=int(rf_cfg.get("n_estimators", 200)),
            random_state=random_seed,
            n_jobs=-1,
        )

    if cfg_models.get("gradient_boosting", {}).get("enabled", True):
        gb_cfg: dict[str, Any] = cfg_models.get("gradient_boosting", {})
        estimators["gradient_boosting"] = GradientBoostingClassifier(
            n_estimators=int(gb_cfg.get("n_estimators", 150)),
            random_state=random_seed,
        )

    if cfg_models.get("hist_gradient_boosting", {}).get("enabled", True):
        hgb_cfg: dict[str, Any] = cfg_models.get("hist_gradient_boosting", {})
        estimators["hist_gradient_boosting"] = HistGradientBoostingClassifier(
            max_iter=int(hgb_cfg.get("max_iter", 150)),
            random_state=random_seed,
        )

    if cfg_models.get("xgboost", {}).get("enabled", True):
        xgb_cfg: dict[str, Any] = cfg_models.get("xgboost", {})
        estimators["xgboost"] = XGBClassifier(
            eval_metric=str(xgb_cfg.get("eval_metric", "logloss")),
            random_state=random_seed,
            n_jobs=-1,
        )

    return estimators


def wrap_estimator_in_pipeline(
    estimator: BaseEstimator,
    include_engineered_features: bool = True,
) -> Pipeline:
    """Wrap an unfitted estimator with the standard preprocessing pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_preprocessing_pipeline(
                    include_engineered_features=include_engineered_features
                ),
            ),
            ("classifier", estimator),
        ]
    )
