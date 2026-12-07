"""Exploratory Data Analysis (EDA) computation, visualization, and reporting."""

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots
from pydantic import BaseModel
from scipy import stats

from underwriting.data.loader import load_processed_german_credit
from underwriting.data.schema import (
    BINARY_TARGET_COLUMN,
    CATEGORICAL_COLUMN_NAMES,
    NUMERICAL_COLUMN_NAMES,
    TARGET_COLUMN,
    get_human_readable_label,
)
from underwriting.utils.config import get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger(__name__)

GOOD_COLOR = "#1f77b4"
BAD_COLOR = "#d62728"
PALETTE = {"good": GOOD_COLOR, "bad": BAD_COLOR}


class EDASummary(BaseModel):
    """Structured EDA findings computed directly from the dataset."""

    generated_at_utc: str
    n_rows: int
    n_columns: int
    dtypes: dict[str, str]
    missing_counts: dict[str, int]
    duplicate_rows: int
    target_counts: dict[str, int]
    target_proportions: dict[str, float]
    imbalance_ratio_good_to_bad: float
    numerical_stats: dict[str, dict[str, float]]
    iqr_outliers: dict[str, dict[str, float]]
    numerical_target_comparison: dict[str, dict[str, float]]
    categorical_target_associations: list[dict[str, Any]]
    correlation_with_binary_target: dict[str, float]


def _cramers_v(contingency: pd.DataFrame) -> float:
    """Compute bias-corrected Cramér's V association between two categorical variables."""
    if contingency.empty or contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return 0.0
    chi2 = float(stats.chi2_contingency(contingency)[0])
    n = float(contingency.to_numpy().sum())
    if n <= 1.0:
        return 0.0
    phi2 = chi2 / n
    r, k = contingency.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    return float(math.sqrt(phi2_corr / denom))


def compute_eda_summary(df: pd.DataFrame) -> EDASummary:
    """Compute comprehensive EDA statistics without fabricating any metrics."""
    n_rows, n_cols = df.shape
    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing_counts = {str(col): int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())

    target_counts = {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().items()}
    total = max(sum(target_counts.values()), 1)
    target_proportions = {k: round(v / total, 4) for k, v in target_counts.items()}
    good_cnt = target_counts.get("good", 0)
    bad_cnt = target_counts.get("bad", 0)
    imbalance_ratio = round(good_cnt / bad_cnt, 4) if bad_cnt > 0 else 0.0

    numerical_stats: dict[str, dict[str, float]] = {}
    iqr_outliers: dict[str, dict[str, float]] = {}
    numerical_target_comparison: dict[str, dict[str, float]] = {}

    for col in NUMERICAL_COLUMN_NAMES:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum()) if iqr > 0 else 0

        numerical_stats[col] = {
            "mean": round(float(series.mean()), 4),
            "median": float(series.median()),
            "std": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 4),
            "min": float(series.min()),
            "q1": q1,
            "q3": q3,
            "max": float(series.max()),
            "skewness": round(float(series.skew()), 4) if len(series) > 2 else 0.0,
        }
        iqr_outliers[col] = {
            "count": float(outlier_count),
            "pct": round((outlier_count / max(len(series), 1)) * 100.0, 2),
            "lower_fence": round(lower, 2),
            "upper_fence": round(upper, 2),
        }

        good_vals = df.loc[df[TARGET_COLUMN] == "good", col].dropna()
        bad_vals = df.loc[df[TARGET_COLUMN] == "bad", col].dropna()
        if not good_vals.empty and not bad_vals.empty:
            _, p_val = stats.mannwhitneyu(good_vals, bad_vals, alternative="two-sided")
            numerical_target_comparison[col] = {
                "good_mean": round(float(good_vals.mean()), 4),
                "bad_mean": round(float(bad_vals.mean()), 4),
                "good_median": float(good_vals.median()),
                "bad_median": float(bad_vals.median()),
                "mann_whitney_p": round(float(p_val), 6),
            }

    categorical_target_associations: list[dict[str, Any]] = []
    for col in CATEGORICAL_COLUMN_NAMES:
        contingency = pd.crosstab(df[col], df[TARGET_COLUMN])
        chi2_p = (
            float(stats.chi2_contingency(contingency)[1])
            if contingency.shape[0] > 1 and contingency.shape[1] > 1
            else 1.0
        )
        cramers_v = _cramers_v(contingency)
        bad_rates = (
            df.assign(is_bad=(df[TARGET_COLUMN] == "bad").astype(int))
            .groupby(col, observed=False)["is_bad"]
            .agg(["count", "mean"])
        )
        categories_detail = [
            {
                "code": str(code),
                "label": get_human_readable_label(col, str(code)),
                "count": int(row["count"]),
                "bad_rate": round(float(row["mean"]), 4),
            }
            for code, row in bad_rates.iterrows()
        ]
        categorical_target_associations.append(
            {
                "feature": col,
                "n_unique": int(df[col].nunique()),
                "cramers_v": round(cramers_v, 4),
                "chi2_p_value": round(chi2_p, 6),
                "categories": categories_detail,
            }
        )

    categorical_target_associations.sort(key=lambda item: float(item["cramers_v"]), reverse=True)

    corr_cols = [*NUMERICAL_COLUMN_NAMES]
    if BINARY_TARGET_COLUMN in df.columns:
        corr_cols.append(BINARY_TARGET_COLUMN)
    corr_matrix = df[corr_cols].corr(numeric_only=True)
    corr_with_target: dict[str, float] = {}
    if BINARY_TARGET_COLUMN in corr_matrix.columns:
        for col in NUMERICAL_COLUMN_NAMES:
            corr_with_target[col] = round(float(corr_matrix.loc[col, BINARY_TARGET_COLUMN]), 4)

    return EDASummary(
        generated_at_utc=datetime.now(UTC).isoformat(),
        n_rows=n_rows,
        n_columns=n_cols,
        dtypes=dtypes,
        missing_counts=missing_counts,
        duplicate_rows=duplicate_rows,
        target_counts=target_counts,
        target_proportions=target_proportions,
        imbalance_ratio_good_to_bad=imbalance_ratio,
        numerical_stats=numerical_stats,
        iqr_outliers=iqr_outliers,
        numerical_target_comparison=numerical_target_comparison,
        categorical_target_associations=categorical_target_associations,
        correlation_with_binary_target=corr_with_target,
    )


def _plot_target_distribution(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate target class distribution & imbalance charts (PNG + HTML)."""
    counts = df[TARGET_COLUMN].value_counts().reindex(["good", "bad"]).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.values, color=[GOOD_COLOR, BAD_COLOR], width=0.55)
    total = max(len(df), 1)
    for bar, val in zip(bars, counts.values, strict=True):
        pct = (val / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(total * 0.015, 0.5),
            f"{int(val)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Credit Risk Target Distribution (Class Imbalance)", fontsize=13, pad=12)
    ax.set_xlabel("Credit Risk Class")
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(counts.values) * 1.18)
    sns.despine(ax=ax)
    fig.tight_layout()
    png_path = figures_dir / "target_distribution.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    plotly_fig = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_map=PALETTE,
        text=[f"{int(v)} ({(v / total) * 100:.1f}%)" for v in counts.values],
        title="Credit Risk Target Distribution (1=Good, 2=Bad)",
        labels={"x": "Credit Risk", "y": "Number of Instances"},
    )
    plotly_fig.update_layout(showlegend=False, template="plotly_white")
    html_path = figures_dir / "target_distribution.html"
    plotly_fig.write_html(str(html_path), include_plotlyjs="cdn")
    return [png_path, html_path]


def _plot_missing_and_duplicates(summary: EDASummary, figures_dir: Path) -> list[Path]:
    """Generate missing-value & duplicate diagnostic summary chart."""
    cols = list(summary.missing_counts.keys())
    vals = list(summary.missing_counts.values())

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(cols[::-1], vals[::-1], color="#4c78a8")
    ax.set_title(
        f"Missing Values per Column & Duplicate Rows (Duplicates = {summary.duplicate_rows})",
        fontsize=12,
    )
    ax.set_xlabel("Missing Value Count")
    ax.set_xlim(0, max(max(vals, default=0), 1))
    sns.despine(ax=ax)
    fig.tight_layout()
    png_path = figures_dir / "missing_and_duplicates.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return [png_path]


def _plot_numerical_distributions(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate histograms and KDE plots for all 7 numerical features."""
    n_feats = len(NUMERICAL_COLUMN_NAMES)
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    axes_flat = axes.flatten()

    for idx, col in enumerate(NUMERICAL_COLUMN_NAMES):
        ax = axes_flat[idx]
        sns.histplot(df[col], kde=True, ax=ax, color=GOOD_COLOR, bins=20)
        ax.set_title(col, fontsize=11)
        ax.set_xlabel("")
        sns.despine(ax=ax)

    for idx in range(n_feats, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Numerical Feature Distributions", fontsize=14, y=0.99)
    fig.tight_layout()
    png_path = figures_dir / "numerical_distributions.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    plotly_fig = make_subplots(rows=3, cols=3, subplot_titles=NUMERICAL_COLUMN_NAMES)
    for idx, col in enumerate(NUMERICAL_COLUMN_NAMES):
        row = idx // 3 + 1
        col_idx = idx % 3 + 1
        plotly_fig.add_trace(
            go.Histogram(x=df[col], name=col, marker_color=GOOD_COLOR),
            row=row,
            col=col_idx,
        )
    plotly_fig.update_layout(
        title="Interactive Numerical Feature Distributions",
        showlegend=False,
        height=850,
        template="plotly_white",
    )
    html_path = figures_dir / "numerical_distributions.html"
    plotly_fig.write_html(str(html_path), include_plotlyjs="cdn")
    return [png_path, html_path]


def _plot_outlier_boxplots(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate boxplots for numerical outlier inspection (PNG + HTML)."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes_flat = axes.flatten()

    for idx, col in enumerate(NUMERICAL_COLUMN_NAMES):
        ax = axes_flat[idx]
        sns.boxplot(x=df[col], ax=ax, color="#72b7b2")
        ax.set_title(f"{col} (Outlier Check)", fontsize=11)
        ax.set_xlabel("")
        sns.despine(ax=ax)

    for idx in range(len(NUMERICAL_COLUMN_NAMES), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Numerical Feature Outlier Analysis (Tukey Boxplots)", fontsize=14, y=0.99)
    fig.tight_layout()
    png_path = figures_dir / "numerical_outliers_boxplot.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    plotly_fig = make_subplots(rows=3, cols=3, subplot_titles=NUMERICAL_COLUMN_NAMES)
    for idx, col in enumerate(NUMERICAL_COLUMN_NAMES):
        plotly_fig.add_trace(
            go.Box(x=df[col], name=col, marker_color="#72b7b2"),
            row=idx // 3 + 1,
            col=idx % 3 + 1,
        )
    plotly_fig.update_layout(
        title="Interactive Outlier Analysis (Numerical Features)",
        showlegend=False,
        height=850,
        template="plotly_white",
    )
    html_path = figures_dir / "numerical_outliers_boxplot.html"
    plotly_fig.write_html(str(html_path), include_plotlyjs="cdn")
    return [png_path, html_path]


def _plot_categorical_distributions(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate frequency bar plots across all 13 categorical features."""
    fig, axes = plt.subplots(5, 3, figsize=(16, 19))
    axes_flat = axes.flatten()

    for idx, col in enumerate(CATEGORICAL_COLUMN_NAMES):
        ax = axes_flat[idx]
        counts = df[col].value_counts()
        labels = [f"{code}: {get_human_readable_label(col, str(code))}" for code in counts.index]
        short_labels = [lbl if len(lbl) <= 28 else lbl[:25] + "..." for lbl in labels]
        ax.barh(short_labels[::-1], counts.values[::-1], color="#4c78a8")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8)
        sns.despine(ax=ax)

    for idx in range(len(CATEGORICAL_COLUMN_NAMES), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Categorical Feature Distributions", fontsize=15, y=0.995)
    fig.tight_layout()
    png_path = figures_dir / "categorical_distributions.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return [png_path]


def _plot_correlation_heatmap(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate Pearson correlation heatmap across numerical features and binary target."""
    cols = [*NUMERICAL_COLUMN_NAMES]
    if BINARY_TARGET_COLUMN in df.columns:
        cols.append(BINARY_TARGET_COLUMN)
    corr = df[cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numerical Features & Credit Risk Binary Target)", pad=12)
    fig.tight_layout()
    png_path = figures_dir / "correlation_heatmap.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    plotly_fig = px.imshow(
        corr.round(3),
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap (Numerical Features & Binary Target)",
    )
    plotly_fig.update_layout(template="plotly_white")
    html_path = figures_dir / "correlation_heatmap.html"
    plotly_fig.write_html(str(html_path), include_plotlyjs="cdn")
    return [png_path, html_path]


def _plot_feature_relationships(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Visualize key bivariate feature relationships colored by credit risk."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(
        data=df,
        x="duration_months",
        y="credit_amount",
        hue=TARGET_COLUMN,
        palette=PALETTE,
        alpha=0.7,
        ax=axes[0],
    )
    axes[0].set_title("Credit Amount vs. Loan Duration by Credit Risk")
    sns.despine(ax=axes[0])

    sns.scatterplot(
        data=df,
        x="age_years",
        y="credit_amount",
        hue=TARGET_COLUMN,
        palette=PALETTE,
        alpha=0.7,
        ax=axes[1],
    )
    axes[1].set_title("Credit Amount vs. Applicant Age by Credit Risk")
    sns.despine(ax=axes[1])

    fig.tight_layout()
    png_path = figures_dir / "feature_relationships.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    plotly_fig = px.scatter(
        df,
        x="duration_months",
        y="credit_amount",
        color=TARGET_COLUMN,
        color_discrete_map=PALETTE,
        hover_data=["age_years", "checking_account_status", "credit_history"],
        title="Credit Amount vs. Loan Duration by Credit Risk",
        opacity=0.75,
    )
    plotly_fig.update_layout(template="plotly_white")
    html_path = figures_dir / "feature_relationships.html"
    plotly_fig.write_html(str(html_path), include_plotlyjs="cdn")
    return [png_path, html_path]


def _plot_feature_target_relationships(
    df: pd.DataFrame,
    summary: EDASummary,
    figures_dir: Path,
) -> list[Path]:
    """Plot numerical and categorical feature relationships against credit_risk."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERICAL_COLUMN_NAMES):
        ax = axes_flat[idx]
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            order=["good", "bad"],
            palette=PALETTE,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{col} vs. Credit Risk", fontsize=11)
        ax.set_xlabel("")
        sns.despine(ax=ax)

    for idx in range(len(NUMERICAL_COLUMN_NAMES), len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.suptitle("Numerical Features by Credit Risk Class", fontsize=14, y=0.99)
    fig.tight_layout()
    num_png = figures_dir / "feature_target_numerical.png"
    fig.savefig(num_png, dpi=150)
    plt.close(fig)

    top_cats = summary.categorical_target_associations[:6]
    fig_cat, axes_cat = plt.subplots(2, 3, figsize=(16, 9.5))
    axes_cat_flat = axes_cat.flatten()
    for idx, item in enumerate(top_cats):
        ax = axes_cat_flat[idx]
        cats = sorted(item["categories"], key=lambda x: x["bad_rate"])
        labels = [
            f"{c['code']} (n={c['count']})"
            if len(c["label"]) > 22
            else f"{c['label']} (n={c['count']})"
            for c in cats
        ]
        rates = [c["bad_rate"] * 100.0 for c in cats]
        ax.barh(labels, rates, color=BAD_COLOR, alpha=0.85)
        ax.set_title(
            f"{item['feature']} (Cramér's V={item['cramers_v']:.3f})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Bad Credit Risk Rate (%)")
        ax.set_xlim(0, min(100.0, max(rates, default=50.0) * 1.2 + 5.0))
        sns.despine(ax=ax)

    for idx in range(len(top_cats), len(axes_cat_flat)):
        axes_cat_flat[idx].axis("off")

    fig_cat.suptitle(
        "Top Categorical Features Ranked by Association (Cramér's V) with Bad Credit Risk Rate",
        fontsize=13.5,
        y=0.99,
    )
    fig_cat.tight_layout()
    cat_png = figures_dir / "feature_target_categorical.png"
    fig_cat.savefig(cat_png, dpi=150)
    plt.close(fig_cat)

    assoc_df = pd.DataFrame(
        [
            {
                "feature": item["feature"],
                "cramers_v": item["cramers_v"],
                "chi2_p_value": item["chi2_p_value"],
            }
            for item in summary.categorical_target_associations
        ]
    )
    plotly_fig = px.bar(
        assoc_df.sort_values("cramers_v", ascending=True),
        x="cramers_v",
        y="feature",
        orientation="h",
        hover_data=["chi2_p_value"],
        title="Categorical Feature Association with Credit Risk (Cramér's V)",
        labels={"cramers_v": "Cramér's V", "feature": "Feature"},
        color="cramers_v",
        color_continuous_scale="Reds",
    )
    plotly_fig.update_layout(template="plotly_white")
    cat_html = figures_dir / "feature_target_categorical.html"
    plotly_fig.write_html(str(cat_html), include_plotlyjs="cdn")

    return [num_png, cat_png, cat_html]


def generate_eda_report(summary: EDASummary, reports_dir: Path) -> tuple[Path, Path]:
    """Write machine-readable JSON and documented Markdown EDA report."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "eda_summary.json"
    md_path = reports_dir / "eda_report.md"

    json_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    num_table = "\n".join(
        f"| `{col}` | {s['mean']:.2f} | {s['median']:.1f} | {s['std']:.2f} | "
        f"{s['min']:.0f}–{s['max']:.0f} | {s['skewness']:.2f} | "
        f"{int(summary.iqr_outliers[col]['count'])} ({summary.iqr_outliers[col]['pct']:.1f}%) |"
        for col, s in summary.numerical_stats.items()
    )
    num_target_table = "\n".join(
        f"| `{col}` | {cmp['good_mean']:.2f} ({cmp['good_median']:.1f}) | "
        f"{cmp['bad_mean']:.2f} ({cmp['bad_median']:.1f}) | {cmp['mann_whitney_p']:.6f} |"
        for col, cmp in summary.numerical_target_comparison.items()
    )
    cat_table = "\n".join(
        f"| `{item['feature']}` | {item['n_unique']} | {item['cramers_v']:.4f} | "
        f"{item['chi2_p_value']:.6f} |"
        for item in summary.categorical_target_associations
    )

    top_cat = (
        summary.categorical_target_associations[0]
        if summary.categorical_target_associations
        else None
    )
    top_cat_note = (
        f"`{top_cat['feature']}` shows the strongest categorical association with credit risk "
        f"(Cramér's V = `{top_cat['cramers_v']:.4f}`, chi-square p = `{top_cat['chi2_p_value']:.6f}`)."
        if top_cat
        else "No categorical association computed."
    )

    markdown = f"""# Exploratory Data Analysis (EDA) Report

> **Scope Note:** Analysis computed directly from the UCI Statlog German Credit benchmark (`{summary.n_rows}` rows × `{summary.n_columns}` columns). Patterns reflect historical credit-risk benchmark records, not modern automated lending outcomes.

## 1. Dataset Overview & Class Imbalance
- **Generated (UTC):** `{summary.generated_at_utc}`
- **Dimensions:** `{summary.n_rows}` rows × `{summary.n_columns}` columns
- **Missing Values:** `{sum(summary.missing_counts.values())}` total across all columns
- **Exact Duplicate Rows:** `{summary.duplicate_rows}`
- **Target Distribution (`{TARGET_COLUMN}`):** `{summary.target_counts}` (`{summary.target_proportions}`)
- **Class Imbalance Ratio (good : bad):** `{summary.imbalance_ratio_good_to_bad}:1` (70/30 imbalance; moderate enough that stratified splits and calibration/threshold metrics matter more than aggressive synthetic oversampling)

## 2. Numerical Feature Distributions & Outlier Analysis
| Feature | Mean | Median | Std | Range | Skewness | Tukey IQR Outliers |
|---|---:|---:|---:|---:|---:|---:|
{num_table}

- `credit_amount` and `duration_months` exhibit strong positive skewness, producing upper-tail Tukey IQR outliers that represent larger or longer-term historical credit records rather than data corruption.

## 3. Numerical Feature-Target Relationships
| Feature | Good Mean (Median) | Bad Mean (Median) | Mann-Whitney U p-value |
|---|---:|---:|---:|
{num_target_table}

## 4. Categorical Feature Associations with Credit Risk
| Feature | Unique Values | Cramér's V | Chi-Square p-value |
|---|---:|---:|---:|
{cat_table}

- {top_cat_note}

## 5. Generated Figures (`reports/figures/eda/`)
- `target_distribution.png` / `.html` — Class distribution & imbalance
- `missing_and_duplicates.png` — Missing value & duplicate diagnostics
- `numerical_distributions.png` / `.html` — Histograms & KDEs for all 7 numerical attributes
- `numerical_outliers_boxplot.png` / `.html` — Boxplots for Tukey IQR outlier inspection
- `categorical_distributions.png` — Category frequency breakdown across all 13 qualitative attributes
- `correlation_heatmap.png` / `.html` — Pearson correlations across numerical attributes & binary target
- `feature_relationships.png` / `.html` — Bivariate scatter analysis (`duration_months` & `age_years` vs `credit_amount`)
- `feature_target_numerical.png` — Numerical feature boxplots split by `good` vs `bad`
- `feature_target_categorical.png` / `.html` — Bad-risk rate breakdowns and Cramér's V ranking
"""
    md_path.write_text(markdown, encoding="utf-8")
    logger.info("Saved EDA reports to %s and %s", json_path, md_path)
    return json_path, md_path


def run_eda_pipeline(
    df: pd.DataFrame | None = None,
    root_dir: Path | None = None,
) -> tuple[EDASummary, list[Path]]:
    """Run full Phase 3 EDA: compute stats, save PNG/HTML charts, and write EDA reports."""
    cfg = load_app_config()
    root = root_dir or get_project_root()

    dataset = (
        df
        if df is not None
        else load_processed_german_credit(
            root / cfg.paths.processed_dir / "german_credit_clean.parquet"
        )
    )

    figures_dir = root / cfg.paths.eda_figures_dir
    reports_dir = root / cfg.paths.reports_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_eda_summary(dataset)
    generated_files: list[Path] = []
    generated_files.extend(_plot_target_distribution(dataset, figures_dir))
    generated_files.extend(_plot_missing_and_duplicates(summary, figures_dir))
    generated_files.extend(_plot_numerical_distributions(dataset, figures_dir))
    generated_files.extend(_plot_outlier_boxplots(dataset, figures_dir))
    generated_files.extend(_plot_categorical_distributions(dataset, figures_dir))
    generated_files.extend(_plot_correlation_heatmap(dataset, figures_dir))
    generated_files.extend(_plot_feature_relationships(dataset, figures_dir))
    generated_files.extend(_plot_feature_target_relationships(dataset, summary, figures_dir))

    json_path, md_path = generate_eda_report(summary, reports_dir)
    generated_files.extend([json_path, md_path])

    logger.info("EDA pipeline complete | artifacts_generated=%d", len(generated_files))
    return summary, generated_files
