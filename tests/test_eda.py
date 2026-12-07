"""Tests for Phase 3 Exploratory Data Analysis module and visual reports."""

import json
from pathlib import Path

import pandas as pd

from underwriting.data.eda import (
    _cramers_v,
    compute_eda_summary,
    run_eda_pipeline,
)
from underwriting.data.loader import load_processed_german_credit
from underwriting.data.schema import (
    CATEGORICAL_COLUMN_NAMES,
    NUMERICAL_COLUMN_NAMES,
)
from underwriting.utils.config import get_project_root

EXPECTED_EDA_FIGURES = [
    "target_distribution.png",
    "target_distribution.html",
    "missing_and_duplicates.png",
    "numerical_distributions.png",
    "numerical_distributions.html",
    "numerical_outliers_boxplot.png",
    "numerical_outliers_boxplot.html",
    "categorical_distributions.png",
    "correlation_heatmap.png",
    "correlation_heatmap.html",
    "feature_relationships.png",
    "feature_relationships.html",
    "feature_target_numerical.png",
    "feature_target_categorical.png",
    "feature_target_categorical.html",
]


def test_compute_eda_summary_on_processed_data() -> None:
    """Verify EDA summary computes real dimensions, imbalance, and feature associations."""
    df = load_processed_german_credit()
    summary = compute_eda_summary(df)

    assert summary.n_rows == 1000
    assert summary.n_columns == 22
    assert sum(summary.missing_counts.values()) == 0
    assert summary.duplicate_rows == 0
    assert summary.target_counts == {"good": 700, "bad": 300}
    assert round(summary.imbalance_ratio_good_to_bad, 3) == 2.333

    assert set(summary.numerical_stats.keys()) == set(NUMERICAL_COLUMN_NAMES)
    assert set(summary.iqr_outliers.keys()) == set(NUMERICAL_COLUMN_NAMES)
    assert set(summary.numerical_target_comparison.keys()) == set(NUMERICAL_COLUMN_NAMES)
    assert len(summary.categorical_target_associations) == len(CATEGORICAL_COLUMN_NAMES)
    assert set(summary.correlation_with_binary_target.keys()) == set(NUMERICAL_COLUMN_NAMES)

    # Ranked descending by Cramer's V
    v_scores = [float(item["cramers_v"]) for item in summary.categorical_target_associations]
    assert v_scores == sorted(v_scores, reverse=True)
    assert v_scores[0] > 0.0


def test_run_eda_pipeline_generates_all_figures_and_reports(tmp_path: Path) -> None:
    """Verify full EDA pipeline creates all PNG/HTML figures, JSON, and Markdown report."""
    df = load_processed_german_credit()
    summary, generated_files = run_eda_pipeline(df=df, root_dir=tmp_path)

    assert summary.n_rows == 1000
    assert len(generated_files) == len(EXPECTED_EDA_FIGURES) + 2

    figures_dir = tmp_path / "reports" / "figures" / "eda"
    for filename in EXPECTED_EDA_FIGURES:
        target = figures_dir / filename
        assert target.is_file(), f"Missing expected EDA figure: {filename}"
        assert target.stat().st_size > 0

    json_report = tmp_path / "reports" / "eda_summary.json"
    md_report = tmp_path / "reports" / "eda_report.md"
    assert json_report.is_file()
    assert md_report.is_file()

    parsed_json = json.loads(json_report.read_text(encoding="utf-8"))
    assert parsed_json["n_rows"] == 1000
    md_text = md_report.read_text(encoding="utf-8")
    assert "Exploratory Data Analysis (EDA) Report" in md_text
    assert "Cramér's V" in md_text


def test_cramers_v_edge_cases() -> None:
    """Constant or 1x1 contingency tables must safely return 0.0."""
    assert _cramers_v(pd.DataFrame()) == 0.0
    single_row = pd.DataFrame({"good": [5], "bad": [2]})
    assert _cramers_v(single_row) == 0.0


def test_eda_notebook_is_valid_nbformat_json() -> None:
    """Ensure notebooks/01_eda.ipynb is valid JSON notebook structure."""
    nb_path = get_project_root() / "notebooks" / "01_eda.ipynb"
    assert nb_path.is_file()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    assert len(nb_data["cells"]) >= 4
