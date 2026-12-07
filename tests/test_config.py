"""Tests for configuration loading, validation, logging, and exceptions."""

from pathlib import Path

import pytest

from underwriting.utils.config import (
    get_project_root,
    load_all_configs,
    load_app_config,
    load_model_config,
    load_policy_config,
)
from underwriting.utils.exceptions import ConfigurationError
from underwriting.utils.logging import get_logger


def test_project_root_contains_raw_dataset_and_configs() -> None:
    """Verify workspace root resolves correctly and preserves raw dataset files."""
    root = get_project_root()
    assert (root / "configs" / "config.yaml").is_file()
    assert (root / "configs" / "model_config.yaml").is_file()
    assert (root / "configs" / "policy_config.yaml").is_file()
    assert (root / "data" / "raw" / "german.data").is_file()
    assert (root / "data" / "raw" / "german.doc").is_file()


def test_load_all_configs_valid() -> None:
    """Ensure all YAML configuration files parse and pass Pydantic validation."""
    app_cfg, model_cfg, policy_cfg = load_all_configs()

    assert app_cfg.project.random_seed == 42
    assert app_cfg.dataset.target_column == "credit_risk"
    assert app_cfg.dataset.target_mapping == {1: "good", 2: "bad"}
    assert pytest.approx(1.0) == (
        app_cfg.dataset.splits.train_size
        + app_cfg.dataset.splits.val_size
        + app_cfg.dataset.splits.test_size
    )

    assert model_cfg.cross_validation.n_splits >= 2
    assert "sigmoid" in model_cfg.calibration.methods
    assert "isotonic" in model_cfg.calibration.methods

    assert (
        policy_cfg.abstention.default_reject_threshold
        < policy_cfg.abstention.default_approve_threshold
    )
    assert policy_cfg.fairness.min_subgroup_size >= 1


def test_missing_config_raises_configuration_error(tmp_path: Path) -> None:
    """Missing configuration path must raise ConfigurationError."""
    with pytest.raises(ConfigurationError, match="not found"):
        load_app_config(tmp_path / "does_not_exist.yaml")


def test_invalid_split_sum_raises_configuration_error(tmp_path: Path) -> None:
    """Splits that do not sum to 1.0 must fail validation."""
    bad_yaml = tmp_path / "bad_config.yaml"
    bad_yaml.write_text(
        """
project:
  name: "Test"
  version: "0.1.0"
  description: "Test"
  random_seed: 42
paths:
  raw_data_file: "data/raw/german.data"
  raw_doc_file: "data/raw/german.doc"
  interim_dir: "data/interim"
  processed_dir: "data/processed"
  monitoring_dir: "data/monitoring"
  artifacts_dir: "artifacts"
  reports_dir: "reports"
  eda_figures_dir: "reports/figures/eda"
  calibration_figures_dir: "reports/figures/calibration"
  decision_figures_dir: "reports/figures/decision"
  explainability_figures_dir: "reports/figures/explainability"
  fairness_figures_dir: "reports/figures/fairness"
dataset:
  name: "Test"
  source_url: "https://example.com"
  license: "CC BY 4.0"
  target_column: "credit_risk"
  target_mapping:
    1: "good"
    2: "bad"
  positive_class_label: 1
  splits:
    train_size: 0.70
    val_size: 0.20
    test_size: 0.20
    stratify: true
mlflow:
  experiment_name: "test"
  tracking_uri: "mlruns"
logging:
  level: "INFO"
  format: "%(message)s"
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="sum to 1.0"):
        load_app_config(bad_yaml)


def test_invalid_threshold_ordering_raises_configuration_error(tmp_path: Path) -> None:
    """Reject threshold >= approve threshold must fail policy validation."""
    bad_policy = tmp_path / "bad_policy.yaml"
    bad_policy.write_text(
        """
abstention:
  default_approve_threshold: 0.40
  default_reject_threshold: 0.60
  policies:
    broken:
      approve_threshold: 0.50
      reject_threshold: 0.50
cost_matrix:
  false_positive_cost: 5.0
  false_negative_cost: 1.0
  human_review_cost: 0.5
  automated_decision_cost: 0.05
  max_review_rate: 0.40
fairness:
  min_subgroup_size: 30
  sensitive_features: ["foreign_worker"]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid configuration"):
        load_policy_config(bad_policy)


def test_invalid_yaml_syntax_raises_configuration_error(tmp_path: Path) -> None:
    """Malformed YAML must raise ConfigurationError."""
    bad_model = tmp_path / "bad_model.yaml"
    bad_model.write_text("cross_validation: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Malformed YAML"):
        load_model_config(bad_model)


def test_get_logger_is_idempotent_and_avoids_duplicate_handlers() -> None:
    """Calling get_logger repeatedly with the same name keeps one handler."""
    logger_first = get_logger("underwriting.test.logger", level="DEBUG")
    handler_count = len(logger_first.handlers)
    logger_second = get_logger("underwriting.test.logger", level="INFO")

    assert logger_first is logger_second
    assert len(logger_second.handlers) == handler_count
    assert handler_count == 1
