"""Domain-justified feature engineering for German Credit preprocessing."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from underwriting.data.schema import CATEGORICAL_COLUMN_NAMES, NUMERICAL_COLUMN_NAMES

ENGINEERED_NUMERICAL_FEATURES: tuple[str, ...] = (
    "credit_per_month",
    "log_credit_amount",
    "credit_to_age_ratio",
    "has_checking_account",
    "has_savings_account",
)


def derive_age_group(age_series: pd.Series) -> pd.Series:
    """Bucket applicant age into interpretable brackets for fairness diagnostics."""
    bins = [0, 24, 34, 49, 150]
    labels = ["<25", "25-34", "35-49", "50+"]
    return pd.cut(age_series, bins=bins, labels=labels, right=True).astype(str)


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, pre-decision credit-risk ratios and liquidity flags.

    All derived features depend strictly on single-applicant input attributes
    available prior to any credit decision (zero target leakage) and preserve
    NaN values so downstream training-fitted imputers handle missing inputs.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> "DomainFeatureEngineer":
        """Stateless fit recording input and output feature names."""
        del y
        self.input_columns_: list[str] = [str(c) for c in x.columns]
        if self.enabled:
            self.output_columns_: list[str] = [
                *self.input_columns_,
                *ENGINEERED_NUMERICAL_FEATURES,
            ]
        else:
            self.output_columns_ = list(self.input_columns_)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Compute domain-justified features consistently for training and inference."""
        df = x.copy()
        if not self.enabled:
            return df

        credit_amount = pd.to_numeric(df["credit_amount"], errors="coerce")
        duration_months = pd.to_numeric(df["duration_months"], errors="coerce").clip(lower=1)
        age_years = pd.to_numeric(df["age_years"], errors="coerce").clip(lower=18)

        df["credit_per_month"] = credit_amount / duration_months
        df["log_credit_amount"] = np.log1p(credit_amount.clip(lower=0))
        df["credit_to_age_ratio"] = credit_amount / age_years

        checking = df["checking_account_status"]
        df["has_checking_account"] = np.where(
            checking.isna(),
            np.nan,
            (checking.astype(str) != "A14").astype(float),
        )

        savings = df["savings_account"]
        df["has_savings_account"] = np.where(
            savings.isna(),
            np.nan,
            (savings.astype(str) != "A65").astype(float),
        )
        return df

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return output column names for sklearn pipeline compatibility."""
        base = list(input_features) if input_features is not None else self.input_columns_
        if self.enabled:
            return np.asarray([*base, *ENGINEERED_NUMERICAL_FEATURES], dtype=object)
        return np.asarray(base, dtype=object)


def get_preprocessing_feature_lists(
    include_engineered_features: bool = True,
) -> tuple[list[str], list[str]]:
    """Return numerical and categorical feature lists after feature engineering."""
    numerical = list(NUMERICAL_COLUMN_NAMES)
    if include_engineered_features:
        numerical.extend(ENGINEERED_NUMERICAL_FEATURES)
    categorical = list(CATEGORICAL_COLUMN_NAMES)
    return numerical, categorical
