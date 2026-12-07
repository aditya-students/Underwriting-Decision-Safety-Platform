"""YAML configuration loading and Pydantic schema validation."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from underwriting.utils.exceptions import ConfigurationError


class ProjectMetaConfig(BaseModel):
    """Top-level project metadata and reproducibility seed."""

    name: str
    version: str
    description: str
    random_seed: int = Field(ge=0)


class PathsConfig(BaseModel):
    """Workspace-relative paths for data, artifacts, and reports."""

    raw_data_file: str
    raw_doc_file: str
    interim_dir: str
    processed_dir: str
    monitoring_dir: str
    artifacts_dir: str
    reports_dir: str
    eda_figures_dir: str
    calibration_figures_dir: str
    decision_figures_dir: str
    explainability_figures_dir: str
    fairness_figures_dir: str


class DatasetSplitConfig(BaseModel):
    """Stratified dataset split proportions."""

    train_size: float = Field(gt=0.0, lt=1.0)
    val_size: float = Field(gt=0.0, lt=1.0)
    test_size: float = Field(gt=0.0, lt=1.0)
    stratify: bool = True

    @model_validator(mode="after")
    def validate_split_sum(self) -> "DatasetSplitConfig":
        """Ensure train, validation, and test proportions sum to 1.0."""
        total = self.train_size + self.val_size + self.test_size
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split proportions must sum to 1.0, got {total:.6f}")
        return self


class DatasetConfig(BaseModel):
    """Dataset provenance, target mapping, and split settings."""

    name: str
    source_url: str
    license: str
    target_column: str
    target_mapping: dict[int, str]
    positive_class_label: int
    splits: DatasetSplitConfig


class MlflowConfig(BaseModel):
    """MLflow experiment tracking settings."""

    experiment_name: str
    tracking_uri: str


class LoggingConfig(BaseModel):
    """Logging format and default verbosity."""

    level: str
    format: str


class AppConfig(BaseModel):
    """Root application configuration loaded from configs/config.yaml."""

    project: ProjectMetaConfig
    paths: PathsConfig
    dataset: DatasetConfig
    mlflow: MlflowConfig
    logging: LoggingConfig


class CrossValidationConfig(BaseModel):
    """Cross-validation strategy configuration."""

    n_splits: int = Field(ge=2)
    shuffle: bool = True
    scoring: str


class TuningConfig(BaseModel):
    """Hyperparameter search settings."""

    method: str
    n_iter: int = Field(ge=1)
    n_jobs: int


class CalibrationConfig(BaseModel):
    """Probability calibration and ECE configuration."""

    methods: list[str]
    cv_folds: int = Field(ge=2)
    ece_n_bins: int = Field(ge=2)


class ModelConfig(BaseModel):
    """Model training, tuning, and calibration configuration."""

    cross_validation: CrossValidationConfig
    tuning: TuningConfig
    models: dict[str, dict[str, Any]]
    calibration: CalibrationConfig


class ThresholdPair(BaseModel):
    """Approve/reject threshold pair with consistency invariant."""

    approve_threshold: float = Field(gt=0.0, lt=1.0)
    reject_threshold: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_ordering(self) -> "ThresholdPair":
        """Require reject_threshold < approve_threshold to define a review band."""
        if self.reject_threshold >= self.approve_threshold:
            raise ValueError("reject_threshold must be strictly less than approve_threshold")
        return self


class AbstentionConfig(BaseModel):
    """Confidence-based abstention thresholds and preset policies."""

    default_approve_threshold: float = Field(gt=0.0, lt=1.0)
    default_reject_threshold: float = Field(gt=0.0, lt=1.0)
    policies: dict[str, ThresholdPair]

    @model_validator(mode="after")
    def validate_default_ordering(self) -> "AbstentionConfig":
        """Require default_reject_threshold < default_approve_threshold."""
        if self.default_reject_threshold >= self.default_approve_threshold:
            raise ValueError(
                "default_reject_threshold must be strictly less than default_approve_threshold"
            )
        return self


class CostMatrixConfig(BaseModel):
    """Illustrative cost assumptions for educational simulation."""

    false_positive_cost: float = Field(ge=0.0)
    false_negative_cost: float = Field(ge=0.0)
    human_review_cost: float = Field(ge=0.0)
    automated_decision_cost: float = Field(ge=0.0)
    max_review_rate: float = Field(gt=0.0, le=1.0)


class FairnessConfig(BaseModel):
    """Subgroup diagnostic thresholds and protected-attribute settings."""

    min_subgroup_size: int = Field(ge=1)
    sensitive_features: list[str]


class PolicyConfig(BaseModel):
    """Decision-policy, cost, and fairness configuration."""

    abstention: AbstentionConfig
    cost_matrix: CostMatrixConfig
    fairness: FairnessConfig


def get_project_root() -> Path:
    """Resolve the repository root directory from this module's location."""
    return Path(__file__).resolve().parents[3]


def _load_yaml_model[ConfigT: BaseModel](path: Path, schema: type[ConfigT]) -> ConfigT:
    """Read a YAML file and validate its contents against a Pydantic model."""
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in {path}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigurationError(f"Configuration root must be a mapping in {path}")

    try:
        return schema.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration in {path}: {exc}") from exc


def load_app_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate ``configs/config.yaml``."""
    target = config_path or (get_project_root() / "configs" / "config.yaml")
    return _load_yaml_model(target, AppConfig)


def load_model_config(config_path: Path | None = None) -> ModelConfig:
    """Load and validate ``configs/model_config.yaml``."""
    target = config_path or (get_project_root() / "configs" / "model_config.yaml")
    return _load_yaml_model(target, ModelConfig)


def load_policy_config(config_path: Path | None = None) -> PolicyConfig:
    """Load and validate ``configs/policy_config.yaml``."""
    target = config_path or (get_project_root() / "configs" / "policy_config.yaml")
    return _load_yaml_model(target, PolicyConfig)


def load_all_configs(
    configs_dir: Path | None = None,
) -> tuple[AppConfig, ModelConfig, PolicyConfig]:
    """Load and validate all three YAML configuration files."""
    base_dir = configs_dir or (get_project_root() / "configs")
    return (
        load_app_config(base_dir / "config.yaml"),
        load_model_config(base_dir / "model_config.yaml"),
        load_policy_config(base_dir / "policy_config.yaml"),
    )
