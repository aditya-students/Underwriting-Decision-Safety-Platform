"""Schema, feature definitions, target mapping, and provenance for UCI German Credit."""

from dataclasses import dataclass
from typing import Any

from underwriting.utils.exceptions import DataValidationError


@dataclass(frozen=True)
class NumericalFeatureSpec:
    """Validation specification for a numerical feature."""

    name: str
    description: str
    min_value: float
    max_value: float
    is_integer: bool = True


@dataclass(frozen=True)
class CategoricalFeatureSpec:
    """Validation specification and code descriptions for a categorical feature."""

    name: str
    description: str
    allowed_codes: dict[str, str]


DATASET_PROVENANCE: dict[str, Any] = {
    "title": "Statlog (German Credit Data)",
    "source": "UCI Machine Learning Repository",
    "url": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
    "uci_dataset_id": 144,
    "donor": "Prof. Dr. Hans Hofmann, Institut für Statistik und Ökonometrie, Universität Hamburg",
    "license": "CC BY 4.0",
    "num_instances": 1000,
    "num_features": 20,
    "num_numerical_features": 7,
    "num_categorical_features": 13,
    "target_column": "credit_risk",
    "raw_target_mapping": {1: "good", 2: "bad"},
    "binary_target_mapping": {"good": 1, "bad": 0},
    "documented_cost_matrix": {
        "description": "Relative cost asymmetry from original german.doc (1=Good, 2=Bad).",
        "false_positive_cost_bad_predicted_good": 5,
        "false_negative_cost_good_predicted_bad": 1,
    },
    "intended_use": (
        "Historical credit-risk classification benchmark for educational decision-safety "
        "demonstration only. Does NOT represent modern loan approval decisions."
    ),
    "limitations_and_biases": [
        "Historical dataset (1994) denominated in Deutsche Marks (DM), not modern currency.",
        "Small sample size (1,000 instances), limiting statistical power in rare subgroups.",
        "Attribute 9 ('personal_status_sex') conflates sex and marital status; code A95 "
        "('female : single') is documented in german.doc but has 0 observations in german.data.",
        "Attribute 20 ('foreign_worker') is heavily imbalanced (~96.3% A201 'yes').",
        "No timestamps exist, preventing true temporal out-of-time validation.",
        "Dataset reflects historical institutional lending patterns rather than unbiased outcomes.",
    ],
}

FEATURE_COLUMN_ORDER: tuple[str, ...] = (
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_duration",
    "installment_rate_pct",
    "personal_status_sex",
    "other_debtors_guarantors",
    "present_residence_since",
    "property",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits_count",
    "job",
    "dependents_count",
    "telephone",
    "foreign_worker",
)

TARGET_COLUMN = "credit_risk"
BINARY_TARGET_COLUMN = "credit_risk_binary"
RAW_TARGET_MAPPING: dict[int, str] = {1: "good", 2: "bad"}
BINARY_TARGET_MAPPING: dict[str, int] = {"good": 1, "bad": 0}
POST_OUTCOME_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {TARGET_COLUMN, BINARY_TARGET_COLUMN, "raw_credit_risk"}
)

NUMERICAL_FEATURES: dict[str, NumericalFeatureSpec] = {
    "duration_months": NumericalFeatureSpec(
        name="duration_months",
        description="Loan duration in months (Attribute 2)",
        min_value=1,
        max_value=120,
    ),
    "credit_amount": NumericalFeatureSpec(
        name="credit_amount",
        description="Credit amount in Deutsche Marks (Attribute 5)",
        min_value=1,
        max_value=1_000_000,
    ),
    "installment_rate_pct": NumericalFeatureSpec(
        name="installment_rate_pct",
        description="Installment rate in percentage tier of disposable income (Attribute 8)",
        min_value=1,
        max_value=4,
    ),
    "present_residence_since": NumericalFeatureSpec(
        name="present_residence_since",
        description="Present residence duration tier (Attribute 11)",
        min_value=1,
        max_value=4,
    ),
    "age_years": NumericalFeatureSpec(
        name="age_years",
        description="Applicant age in years (Attribute 13)",
        min_value=18,
        max_value=120,
    ),
    "existing_credits_count": NumericalFeatureSpec(
        name="existing_credits_count",
        description="Number of existing credits at this bank (Attribute 16)",
        min_value=1,
        max_value=50,
    ),
    "dependents_count": NumericalFeatureSpec(
        name="dependents_count",
        description="Number of people liable to provide maintenance for (Attribute 18)",
        min_value=1,
        max_value=20,
    ),
}

CATEGORICAL_FEATURES: dict[str, CategoricalFeatureSpec] = {
    "checking_account_status": CategoricalFeatureSpec(
        name="checking_account_status",
        description="Status of existing checking account (Attribute 1)",
        allowed_codes={
            "A11": "< 0 DM",
            "A12": "0 <= ... < 200 DM",
            "A13": ">= 200 DM / salary >= 1 year",
            "A14": "no checking account",
        },
    ),
    "credit_history": CategoricalFeatureSpec(
        name="credit_history",
        description="Credit history (Attribute 3)",
        allowed_codes={
            "A30": "no credits taken / all paid duly",
            "A31": "all credits at this bank paid duly",
            "A32": "existing credits paid duly till now",
            "A33": "delay in paying off in the past",
            "A34": "critical account / other credits existing",
        },
    ),
    "purpose": CategoricalFeatureSpec(
        name="purpose",
        description="Credit purpose (Attribute 4)",
        allowed_codes={
            "A40": "car (new)",
            "A41": "car (used)",
            "A42": "furniture/equipment",
            "A43": "radio/television",
            "A44": "domestic appliances",
            "A45": "repairs",
            "A46": "education",
            "A47": "vacation (documented; absent in data)",
            "A48": "retraining",
            "A49": "business",
            "A410": "others",
        },
    ),
    "savings_account": CategoricalFeatureSpec(
        name="savings_account",
        description="Savings account / bonds (Attribute 6)",
        allowed_codes={
            "A61": "< 100 DM",
            "A62": "100 <= ... < 500 DM",
            "A63": "500 <= ... < 1000 DM",
            "A64": ">= 1000 DM",
            "A65": "unknown / no savings account",
        },
    ),
    "employment_duration": CategoricalFeatureSpec(
        name="employment_duration",
        description="Present employment since (Attribute 7)",
        allowed_codes={
            "A71": "unemployed",
            "A72": "< 1 year",
            "A73": "1 <= ... < 4 years",
            "A74": "4 <= ... < 7 years",
            "A75": ">= 7 years",
        },
    ),
    "personal_status_sex": CategoricalFeatureSpec(
        name="personal_status_sex",
        description="Personal status and sex (Attribute 9)",
        allowed_codes={
            "A91": "male : divorced/separated",
            "A92": "female : divorced/separated/married",
            "A93": "male : single",
            "A94": "male : married/widowed",
            "A95": "female : single (documented; absent in data)",
        },
    ),
    "other_debtors_guarantors": CategoricalFeatureSpec(
        name="other_debtors_guarantors",
        description="Other debtors / guarantors (Attribute 10)",
        allowed_codes={
            "A101": "none",
            "A102": "co-applicant",
            "A103": "guarantor",
        },
    ),
    "property": CategoricalFeatureSpec(
        name="property",
        description="Property ownership (Attribute 12)",
        allowed_codes={
            "A121": "real estate",
            "A122": "building society savings / life insurance",
            "A123": "car or other (not in Attribute 6)",
            "A124": "unknown / no property",
        },
    ),
    "other_installment_plans": CategoricalFeatureSpec(
        name="other_installment_plans",
        description="Other installment plans (Attribute 14)",
        allowed_codes={
            "A141": "bank",
            "A142": "stores",
            "A143": "none",
        },
    ),
    "housing": CategoricalFeatureSpec(
        name="housing",
        description="Housing status (Attribute 15)",
        allowed_codes={
            "A151": "rent",
            "A152": "own",
            "A153": "for free",
        },
    ),
    "job": CategoricalFeatureSpec(
        name="job",
        description="Employment skill / job category (Attribute 17)",
        allowed_codes={
            "A171": "unemployed / unskilled - non-resident",
            "A172": "unskilled - resident",
            "A173": "skilled employee / official",
            "A174": "management / self-employed / highly qualified",
        },
    ),
    "telephone": CategoricalFeatureSpec(
        name="telephone",
        description="Registered telephone indicator (Attribute 19)",
        allowed_codes={
            "A191": "none",
            "A192": "yes, registered under customer's name",
        },
    ),
    "foreign_worker": CategoricalFeatureSpec(
        name="foreign_worker",
        description="Foreign worker indicator (Attribute 20)",
        allowed_codes={
            "A201": "yes",
            "A202": "no",
        },
    ),
}

NUMERICAL_COLUMN_NAMES: tuple[str, ...] = tuple(
    col for col in FEATURE_COLUMN_ORDER if col in NUMERICAL_FEATURES
)
CATEGORICAL_COLUMN_NAMES: tuple[str, ...] = tuple(
    col for col in FEATURE_COLUMN_ORDER if col in CATEGORICAL_FEATURES
)


def assert_no_target_leakage(feature_columns: list[str] | tuple[str, ...]) -> None:
    """Ensure no target or post-outcome columns appear in model feature lists."""
    leaked = sorted(set(feature_columns).intersection(POST_OUTCOME_LEAKAGE_COLUMNS))
    if leaked:
        raise DataValidationError(
            f"Target leakage detected: forbidden columns in feature set: {leaked}"
        )


def get_human_readable_label(feature_name: str, code: str) -> str:
    """Return human-readable label for a categorical code or fall back to raw code."""
    spec = CATEGORICAL_FEATURES.get(feature_name)
    if spec is None:
        return code
    return spec.allowed_codes.get(code, code)
