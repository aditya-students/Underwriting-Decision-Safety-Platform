"""Smoke tests verifying Phase 1 environment, dependencies, and directory layout."""

import importlib

import pytest

from underwriting.utils.config import get_project_root

REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "xgboost",
    "shap",
    "fairlearn",
    "joblib",
    "matplotlib",
    "seaborn",
    "plotly",
    "fastapi",
    "pydantic",
    "uvicorn",
    "streamlit",
    "httpx",
    "mlflow",
    "evidently",
    "yaml",
]

REQUIRED_DIRECTORIES = [
    "app/api/routes",
    "app/api/schemas",
    "app/api/services",
    "app/dashboard/pages",
    "app/dashboard/components",
    "configs",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/monitoring",
    "notebooks",
    "src/underwriting/data",
    "src/underwriting/features",
    "src/underwriting/models",
    "src/underwriting/evaluation",
    "src/underwriting/calibration",
    "src/underwriting/decision",
    "src/underwriting/explainability",
    "src/underwriting/fairness",
    "src/underwriting/monitoring",
    "src/underwriting/reporting",
    "src/underwriting/utils",
    "scripts",
    "artifacts",
    "reports/figures/eda",
    "tests",
    ".github/workflows",
]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_dependency_imports(module_name: str) -> None:
    """Verify every required stack dependency imports cleanly."""
    imported = importlib.import_module(module_name)
    assert imported is not None


@pytest.mark.parametrize("relative_dir", REQUIRED_DIRECTORIES)
def test_required_directory_exists(relative_dir: str) -> None:
    """Verify expected architectural directory layout is present."""
    root = get_project_root()
    assert (root / relative_dir).is_dir()
