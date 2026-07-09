"""Per-algorithm accuracy and subgroup metrics report.

Computes evaluation metrics (such as rank difference, top-k accuracy, and RMSE)
grouped by MQT-Bench algorithm categories. It compares these metrics across
all tuned machine learning pipelines and generates summary tables and plots.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from ml.ml_pipeline import per_group_rank_metrics, rmse, RegressionPipeline
from evaluation.optimization_report import algorithm_class

logger = logging.getLogger("subgroups")


def compute_subgroup_metrics(
        pipelines: Mapping[str, object],
        top_k: tuple[int, ...] = (1, 3),
) -> pd.DataFrame:
    """Calculates performance metrics for specific algorithm subgroups.

        Args:
            pipelines: A dictionary mapping model names to trained pipeline objects.
            top_k: A tuple of integers specifying the 'k' thresholds for top-k accuracy.

        Returns:
            A DataFrame containing performance metrics grouped by model and algorithm category.
    """
    subgroups_metrics_list: list[dict] = []
    for model_name, pipeline in pipelines.items():
        true_target_values, predicted_target_scores, circuit_group_identifiers = pipeline.predictions()

        evaluation_split_df = pipeline.eval_split.df
        configured_pass_counts_array = evaluation_split_df[pipeline.eval_split.config_cols].sum(axis=1).to_numpy()
        configuration_ids_array = evaluation_split_df["config_id"].to_numpy()

        algorithm_categories_array = np.array([algorithm_class(g) for g in circuit_group_identifiers])
        is_regressor = isinstance(pipeline, RegressionPipeline)

        for category in pd.unique(algorithm_categories_array):
            category_filter_mask = algorithm_categories_array == category
            category_true_targets = true_target_values[category_filter_mask]
            category_predicted_scores = predicted_target_scores[category_filter_mask]
            category_circuit_groups = circuit_group_identifiers[category_filter_mask]

            category_pass_counts = configured_pass_counts_array[category_filter_mask]
            category_config_ids = configuration_ids_array[category_filter_mask]
            unique_circuit_count = int(pd.unique(category_circuit_groups).shape[0])

            metrics = per_group_rank_metrics(category_true_targets, category_predicted_scores, category_circuit_groups, category_pass_counts, category_config_ids, top_k=top_k)
            subgroup_metric_dictionary: dict = {
                "model": model_name,
                "category": category,
                "n_circuits": unique_circuit_count,
                "n_rows": int(category_filter_mask.sum()),
                "rd_mean": metrics["rd_mean"],
                "avg_rank_diff": metrics["avg_rank_diff"],
                "regret_mean": metrics["regret_mean"],
                "regret_median": metrics["regret_median"],
            }
            for k in top_k:
                subgroup_metric_dictionary[f"top_{k}_acc"] = metrics.get(f"top_{k}_acc", float("nan"))
            # The regressor predicts absolute optimization ratios, making RMSE valid.
            # The ranker predicts relative relevance scores, rendering RMSE meaningless.
            subgroup_metric_dictionary["rmse"] = rmse(category_true_targets, category_predicted_scores) if is_regressor else float("nan")
            subgroups_metrics_list.append(subgroup_metric_dictionary)

    final_subgroup_metrics_df = pd.DataFrame(subgroups_metrics_list).sort_values(["category", "model"]).reset_index(drop=True)
    return final_subgroup_metrics_df


def plot_subgroup_rd(
    metrics_df: pd.DataFrame,
    out_path: Path,
    *,
    metric: str = "rd_mean",
    title: str | None = None,
) -> Path:
    """Generates a grouped bar chart comparing models across algorithm categories.

    Args:
        metrics_df: The DataFrame containing calculated subgroup metrics.
        out_path: The file path where the plot should be saved.
        metric: The specific metric to plot (defaults to 'rd_mean').
        title: An optional explicit title for the plot.

    Returns:
        The file path to the saved figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metics_df_copy = metrics_df.copy()
    if metric not in metics_df_copy.columns:
        raise KeyError(f"metric {metric!r} not in columns {list(metics_df_copy.columns)}")

    pivoted_metrics_df = metics_df_copy.pivot(index="category", columns="model", values=metric).sort_index()
    model_names_list = list(pivoted_metrics_df.columns)
    algorithm_categories_list = list(pivoted_metrics_df.index)
    model_count = max(len(model_names_list), 1)

    x = np.arange(len(algorithm_categories_list))
    width = 0.8 / model_count
    fig_width = max(8, 0.6 * len(algorithm_categories_list) + 2)
    fig, ax = plt.subplots(figsize=(fig_width, 4.6))
    for i, model_name in enumerate(model_names_list):
        offset = (i - (model_count - 1) / 2) * width
        ax.bar(x + offset, pivoted_metrics_df[model_name].to_numpy(), width, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels(algorithm_categories_list, rotation=60, ha="right")
    formatted_metrics_label = {
        "rd_mean": "Rank Difference (top-1 pick; lower is better)",
        "avg_rank_diff": "avg. absolute rank difference (lower is better)",
        "top_1_acc": "top-1 accuracy (higher is better)",
        "top_3_acc": "top-3 accuracy (higher is better)",
        "rmse": "RMSE on optimization ratio",
        "regret_mean": "mean regret (optimization-ratio units; lower is better)",
        "regret_median": "median regret (optimization-ratio units; lower is better)",
    }.get(metric, metric)
    ax.set_ylabel(formatted_metrics_label)
    ax.set_title(title or f"Per-algorithm {formatted_metrics_label}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def write_subgroup_report(
    metrics_df: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_csv = tables_dir / "subgroup_metrics.csv"
    metrics_df.to_csv(out_csv, index=False)
    logger.info("wrote %s", out_csv)
    plot_subgroup_rd(metrics_df, figures_dir / "subgroup_rd.png", metric="rd_mean")
