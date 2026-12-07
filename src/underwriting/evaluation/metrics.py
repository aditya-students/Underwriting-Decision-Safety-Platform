"""Classification and probability-quality evaluation metrics and charts."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from underwriting.utils.logging import get_logger

logger = get_logger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute discrimination, thresholded classification, and probability metrics.

    Args:
        y_true: Binary ground-truth labels (1=good, 0=bad).
        y_prob: Predicted probability for the positive class (good=1).
        threshold: Probability cutoff for hard binary predictions.

    Returns:
        Dictionary of scalar metrics and confusion matrix components.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "log_loss": round(float(log_loss(y_true_arr, y_prob_arr, labels=[0, 1])), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def predict_positive_probability(model: Pipeline, x_df: pd.DataFrame) -> np.ndarray:
    """Predict positive-class (good=1) probability cleanly for any fitted classifier."""
    proba = np.asarray(model.predict_proba(x_df), dtype=float)
    classes = list(model.classes_)
    pos_idx = classes.index(1) if 1 in classes else -1
    return proba[:, pos_idx]


def evaluate_model_on_dataset(
    model: Pipeline,
    x_df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run inference on ``x_df`` and return computed metrics plus probabilities."""
    y_prob = predict_positive_probability(model, x_df)
    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, threshold=threshold)
    return metrics, y_prob


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    val_probabilities: dict[str, np.ndarray],
    y_val: np.ndarray | pd.Series,
    figures_dir: Path,
    filename_prefix: str = "baseline",
) -> list[Path]:
    """Generate model comparison bar charts, ROC/PR curves, and training-time plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    y_val_arr = np.asarray(y_val, dtype=int)

    # 1. Validation Metrics Bar Comparison (PNG + HTML)
    metrics_to_plot = ["val_roc_auc", "val_pr_auc", "val_f1_score", "val_brier_score"]
    melted = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=metrics_to_plot,
        var_name="metric",
        value_name="value",
    )
    melted["metric"] = melted["metric"].str.replace("val_", "", regex=False)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    models = comparison_df["model_name"].tolist()
    x_pos = np.arange(len(models))
    width = 0.2
    for idx, metric_col in enumerate(metrics_to_plot):
        vals = comparison_df[metric_col].to_numpy()
        ax.bar(
            x_pos + (idx - 1.5) * width,
            vals,
            width=width,
            label=metric_col.replace("val_", ""),
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Validation Model Comparison (Higher AUC/F1 Better; Lower Brier Better)")
    ax.set_ylabel("Score")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    metrics_png = figures_dir / f"{filename_prefix}_model_comparison_metrics.png"
    fig.savefig(metrics_png, dpi=150)
    plt.close(fig)
    generated.append(metrics_png)

    plotly_fig = px.bar(
        melted,
        x="model_name",
        y="value",
        color="metric",
        barmode="group",
        title="Validation Model Comparison Metrics",
        labels={"model_name": "Model", "value": "Score", "metric": "Metric"},
    )
    plotly_fig.update_layout(template="plotly_white", yaxis_range=[0, 1.05])
    metrics_html = figures_dir / f"{filename_prefix}_model_comparison_metrics.html"
    plotly_fig.write_html(str(metrics_html), include_plotlyjs="cdn")
    generated.append(metrics_html)

    # 2. ROC & Precision-Recall Curves on Validation Split
    fig_curves, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for model_name, y_prob in val_probabilities.items():
        fpr, tpr, _ = roc_curve(y_val_arr, y_prob)
        roc_val = roc_auc_score(y_val_arr, y_prob)
        axes[0].plot(fpr, tpr, label=f"{model_name} (AUC={roc_val:.3f})", linewidth=1.8)

        prec, rec, _ = precision_recall_curve(y_val_arr, y_prob)
        pr_val = average_precision_score(y_val_arr, y_prob)
        axes[1].plot(rec, prec, label=f"{model_name} (AP={pr_val:.3f})", linewidth=1.8)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
    axes[0].set_title("Validation ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, frameon=False)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_title("Validation Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5, frameon=False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig_curves.tight_layout()
    curves_png = figures_dir / f"{filename_prefix}_roc_pr_curves.png"
    fig_curves.savefig(curves_png, dpi=150)
    plt.close(fig_curves)
    generated.append(curves_png)

    # 3. Training Time Comparison
    fig_time, ax_time = plt.subplots(figsize=(8.5, 4.5))
    ordered_time = comparison_df.sort_values("fit_time_seconds", ascending=True)
    ax_time.barh(
        ordered_time["model_name"],
        ordered_time["fit_time_seconds"],
        color="#4c78a8",
    )
    ax_time.set_title("Model Training Time Comparison (Seconds)")
    ax_time.set_xlabel("Fit Time (s)")
    ax_time.spines["top"].set_visible(False)
    ax_time.spines["right"].set_visible(False)
    fig_time.tight_layout()
    time_png = figures_dir / f"{filename_prefix}_training_time.png"
    fig_time.savefig(time_png, dpi=150)
    plt.close(fig_time)
    generated.append(time_png)

    logger.info("Saved %d model comparison charts to %s", len(generated), figures_dir)
    return generated
