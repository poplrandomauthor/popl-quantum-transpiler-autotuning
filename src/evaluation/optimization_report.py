"""Generates the optimization performance report and evaluation figures.

Aggregates baseline Qiskit metrics, machine learning predictions, and
oracle (best-case) selections into a comprehensive per-circuit comparison.
It produces summary tables and visualizations, comparing the relative
reductions in 2-qubit gate counts across different quantum algorithms.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger("optimization_report")

# Required schema keys guaranteed to be present in the generated dataset.
_CIRCUIT_ID = "circuit_id"
_CONFIG_ID = "config_id"
_STATUS = "status"
_OPTIMIZED_2Q_GATE_COUNT = "optimized_2q_gate_count"
_BASELINE_2Q_GATE_COUNT = "baseline_2q_gate_count"

_MQT_SUFFIX_RE = re.compile(r"_indep_qiskit_\d+$")
_TRAILING_SIZE_RE = re.compile(r"_\d+$")


def algorithm_class(circuit_id: str) -> str:
    """Extracts the base algorithm category from an MQT-Bench circuit ID.

    Args:
        circuit_id: The full circuit identifier string.

    Returns:
        The core algorithm name, with scaling suffixes removed.

    Examples:
        ae_indep_qiskit_10 -> ae
        groundstate_medium_indep_qiskit_12 -> groundstate_medium
        grover-v-chain_indep_qiskit_7 -> grover-v-chain
    """
    base_algorithm_name = _MQT_SUFFIX_RE.sub("", circuit_id)
    if base_algorithm_name != circuit_id:
        return base_algorithm_name
    return _TRAILING_SIZE_RE.sub("", circuit_id)


def extract_ml_picks(pipeline, *, dataset_generation_df: pd.DataFrame) -> pd.DataFrame:
    """Identifies the optimal configuration chosen by the ML model per circuit.

    Instead of re-running the heavy CustomPassManager, this joins the model's
    top-ranked predictions against the existing dataset to retrieve the
    pre-computed gate counts. Ties are broken deterministically by favoring
    configurations with fewer passes, then by config ID.

    Args:
        pipeline: The trained machine learning pipeline.
        dataset_generation_df: The DataFrame containing pre-computed gate counts.

    Returns:
        A DataFrame with the top configuration and gate count for each circuit.
    """
    true_target_ratios, predicted_target_scores, circuit_group_identifiers = pipeline.predictions()
    evaluation_split_df = pipeline.eval_split.df.reset_index(drop=True).copy()
    if len(evaluation_split_df) != len(predicted_target_scores):
        raise ValueError(
            f"predictions length {len(predicted_target_scores)} != pipeline.eval_split rows {len(evaluation_split_df)}"
        )
    evaluation_split_df["_pred"] = predicted_target_scores

    # Remove conflicting metric columns before the merge to prevent duplicate columns.
    config_cols = pipeline.eval_split.config_cols
    evaluation_split_df["num_passes"] = evaluation_split_df[config_cols].sum(axis=1)

    # Pull pre-computed metrics from the dataset.
    time_cols = [c for c in ("elapsed_sec",) if c in dataset_generation_df.columns]
    metric_cols = [_OPTIMIZED_2Q_GATE_COUNT, "optimization_ratio", *time_cols]
    evaluation_split_df = evaluation_split_df.drop(columns=metric_cols, errors="ignore")
    evaluation_split_df = evaluation_split_df.merge(
        dataset_generation_df[[_CIRCUIT_ID, _CONFIG_ID, *metric_cols]],
        on=[_CIRCUIT_ID, _CONFIG_ID],
        how="left",
        validate="one_to_one",
    )

    evaluation_split_df = evaluation_split_df.sort_values(
        [_CIRCUIT_ID, "_pred", "num_passes", _CONFIG_ID],
        ascending=[True, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    best_configurations_per_circuit = evaluation_split_df.groupby(_CIRCUIT_ID, as_index=False).first()

    return best_configurations_per_circuit[[_CIRCUIT_ID, _CONFIG_ID, _OPTIMIZED_2Q_GATE_COUNT, "optimization_ratio", *time_cols]]


def extract_oracle_picks(dataset_generation_df: pd.DataFrame) -> pd.DataFrame:
    """Determines the absolute best configuration for each circuit.

    The oracle represents the theoretical maximum performance (the lowest
    possible 2-qubit gate count achieved across all valid configurations).

    Args:
        dataset_generation_df: The generated dataset containing all configurations.

    Returns:
        A DataFrame with the single best configuration and gate count per circuit.
    """
    successful_rows_df = dataset_generation_df[dataset_generation_df[_STATUS] == "ok"].copy()
    successful_rows_df = successful_rows_df.dropna(subset=["optimization_ratio"])
    successful_rows_df = successful_rows_df.sort_values(
        [_CIRCUIT_ID, _OPTIMIZED_2Q_GATE_COUNT, _CONFIG_ID],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    best_configurations_per_circuit = successful_rows_df.groupby(_CIRCUIT_ID, as_index=False).first()
    time_cols = [c for c in ("elapsed_sec",) if c in dataset_generation_df.columns]
    return best_configurations_per_circuit[[_CIRCUIT_ID, _CONFIG_ID, _OPTIMIZED_2Q_GATE_COUNT, "optimization_ratio", *time_cols]]


def load_qiskit_baselines(path: Path) -> pd.DataFrame:
    """Loads and filters valid Qiskit baseline gate counts.

        Args:
            path: Path to the Qiskit baselines CSV.

        Returns:
            A DataFrame of successful baseline counts, stripped of execution metadata.
    """
    df = pd.read_csv(path)
    df = df[df["status"] == "ok"].drop(columns=["status", "error_msg", "elapsed_sec"],
                                       errors="ignore")
    return df


def build_comparison(
    dataset_generation_df: pd.DataFrame,
    qiskit_baselines: pd.DataFrame,
    pipelines: Mapping[str, object],
) -> pd.DataFrame:
    """Constructs the comparison table for all optimization methods.

    Args:
        dataset_generation_df: The generated dataset containing oracle metrics.
        qiskit_baselines: The pre-computed Qiskit O0-O3 baselines.
        pipelines: A dictionary of trained ML pipelines.

    Returns:
        A consolidated DataFrame comparing gate counts across all methods.
    """
    # One baseline_2q_gate_count per circuit (the generated dataset CSV has it on every row).
    baseline_gate_counts_per_circuit = (
        dataset_generation_df[[_CIRCUIT_ID, _BASELINE_2Q_GATE_COUNT]]
        .drop_duplicates(subset=[_CIRCUIT_ID])
        .reset_index(drop=True)
    )

    merged_comparison_df = qiskit_baselines.merge(baseline_gate_counts_per_circuit, on=_CIRCUIT_ID, how="inner")

    # Sanity check: Qiskit O0 and the dataset baseline should be identical
    # since both perform translation-only passes.
    if "baseline_cx_O0" in merged_comparison_df.columns and _BASELINE_2Q_GATE_COUNT in merged_comparison_df.columns:
        absolute_gate_count_difference = (merged_comparison_df["baseline_cx_O0"] - merged_comparison_df[_BASELINE_2Q_GATE_COUNT]).abs()
        mismatched_baseline_mask = absolute_gate_count_difference > 0
        if mismatched_baseline_mask.any():
            logger.warning(
                "Qiskit O0 disagrees with the generated dataset baseline on %d/%d circuits "
                "(max abs diff = %.0f). This shouldn't normally happen.",
                int(mismatched_baseline_mask.sum()), len(merged_comparison_df), float(absolute_gate_count_difference.max()),
            )

    for label, pipeline in pipelines.items():
        ml_selected_configurations = extract_ml_picks(pipeline, dataset_generation_df=dataset_generation_df)
        ml_selected_configurations = ml_selected_configurations.rename(columns={
            _CONFIG_ID: f"ml_config_{label}",
            _OPTIMIZED_2Q_GATE_COUNT: f"ml_cx_{label}",
            "optimization_ratio": f"ml_ratio_{label}",
            "elapsed_sec": f"ml_time_{label}",
        })
        merged_comparison_df = merged_comparison_df.merge(ml_selected_configurations, on=_CIRCUIT_ID, how="left", validate="one_to_one")

    oracle_selected_configurations = extract_oracle_picks(dataset_generation_df)
    oracle_selected_configurations = oracle_selected_configurations.rename(columns={
        _CONFIG_ID: "oracle_config_id",
        _OPTIMIZED_2Q_GATE_COUNT: "oracle_cx",
        "optimization_ratio": "oracle_ratio",
        "elapsed_sec": "oracle_time",
    })
    merged_comparison_df = merged_comparison_df.merge(oracle_selected_configurations, on=_CIRCUIT_ID, how="left", validate="one_to_one")

    merged_comparison_df["category"] = merged_comparison_df[_CIRCUIT_ID].map(algorithm_class)
    primary_identifier_columns = [_CIRCUIT_ID, "category"]
    remaining_metric_columns = [column_name for column_name in merged_comparison_df.columns if column_name not in primary_identifier_columns]
    return merged_comparison_df[primary_identifier_columns + remaining_metric_columns]


def aggregate_by_category(
    comparison: pd.DataFrame,
    method_columns: list[str],
) -> pd.DataFrame:
    """
    Calculates aggregated performance metrics grouped by algorithm category.
    Per-category mean / median / reduction for each method column.
    Reduction is defined relative to baseline_cx_O0 (Qiskit's translation-only
    count).
    Circuits with baseline_cx_O0 == 0 (trivial single-qubit circuits) are
    excluded from the reduction statistics but still counted in n_circuits.

    Args:
        comparison: The master comparison DataFrame.
        method_columns: List of columns representing different optimization methods.

    Returns:
        A DataFrame summarizing the mean gate counts and relative reductions per category.
    """
    comparison_df_copy = comparison.copy()
    aggregated_category_metrics_list = []
    for category, category_group_df in comparison_df_copy.groupby("category"):
        total_circuits_in_category = len(category_group_df)
        non_trivial_circuits_dataframe = category_group_df[category_group_df["baseline_cx_O0"] > 0].copy()
        category_metrics_dictionary: dict[str, object] = {"category": category, "n_circuits": total_circuits_in_category}
        for optimization_method_column in method_columns:
            if optimization_method_column not in category_group_df.columns:
                continue
            # Headline mean gate count.
            category_metrics_dictionary[f"{optimization_method_column}_mean_cx"] = float(category_group_df[optimization_method_column].mean())
            if len(non_trivial_circuits_dataframe):
                relative_reduction_per_circuit = 1.0 - non_trivial_circuits_dataframe[optimization_method_column] / non_trivial_circuits_dataframe["baseline_cx_O0"]
                category_metrics_dictionary[f"{optimization_method_column}_mean_reduction"] = float(relative_reduction_per_circuit.mean())
            else:
                category_metrics_dictionary[f"{optimization_method_column}_mean_reduction"] = float("nan")
        aggregated_category_metrics_list.append(category_metrics_dictionary)

    aggregated_metrics_df = pd.DataFrame(aggregated_category_metrics_list).sort_values("category").reset_index(drop=True)
    return aggregated_metrics_df


def head_to_head_vs_qiskit(
    comparison: pd.DataFrame,
    pipelines: Mapping[str, object],
    *,
    levels: tuple[int, ...] = (0, 1, 2, 3),
    include_oracle: bool = True,
) -> pd.DataFrame:
    """
    Computes head-to-head win/draw/loss statistics against Qiskit baselines.

    Trivial circuits (where the baseline gate count is 0) are excluded from 
    win-rate and relative reduction calculations because they could artificially 
    inflate draw rates and skew percentage metrics.
    

    Args:
        comparison: The master comparison DataFrame.
        pipelines: Dictionary of trained ML pipelines.
        levels: Tuple of Qiskit optimization levels to compare against.
        include_oracle: Whether to include the theoretical oracle performance.

    Returns:
        A DataFrame summarizing head-to-head match-ups and reduction statistics.


    Per (method, level) the table reports:

    * n_circuits — circuits with both ml_cx and baseline_cx_OL finite.
    * n_circuits_nontrivial — subset with baseline_cx_OL > 0.
    * wins / draws / losses and the matching *_rate fractions, computed
      on non-trivial circuits only. Trivial (baseline_cx_OL == 0)
      circuits are uninformative (the ML row is also 0), so they are excluded
      from rates rather than silently inflating draw_rate.
    * mean_relative_reduction / median_relative_reduction —
      mean/median(1 - ml_cx / baseline_cx_OL) over non-trivial circuits.
      Median is reported alongside the mean because tiny circuits dominate
      the relative-reduction distribution (4 → 2 is a 50% reduction).
    * mean_absolute_reduction / median_absolute_reduction —
      mean/median(baseline_cx_OL - ml_cx) over all circuits. The
      trivial cases contribute 0 honestly, so no filter is applied.
    """
    method_to_metric_column_map: dict[str, str] = {
        f"ml_{label}": f"ml_cx_{label}" for label in pipelines.keys()
    }
    if include_oracle and "oracle_cx" in comparison.columns:
        method_to_metric_column_map["oracle"] = "oracle_cx"

    head_to_head_rows: list[dict[str, object]] = []
    for method_label, ml_metric_column in method_to_metric_column_map.items():
        if ml_metric_column not in comparison.columns:
            continue
        for qiskit_optimization_level in levels:
            baseline_metric_column = f"baseline_cx_O{qiskit_optimization_level}"
            if baseline_metric_column not in comparison.columns:
                continue

            comparable_circuits_df = comparison[[ml_metric_column, baseline_metric_column]].dropna()
            n_circuits = len(comparable_circuits_df)
            all_ml_gate_counts_array = comparable_circuits_df[ml_metric_column].to_numpy()
            all_baseline_gate_counts_array = comparable_circuits_df[baseline_metric_column].to_numpy()

            non_trivial_circuits_df = comparable_circuits_df[comparable_circuits_df[baseline_metric_column] > 0]
            non_trivial_circuit_count = len(non_trivial_circuits_df)
            non_trivial_ml_gate_counts_array = non_trivial_circuits_df[ml_metric_column].to_numpy()
            non_trivial_baseline_gate_counts_array = non_trivial_circuits_df[baseline_metric_column].to_numpy()

            wins = int((non_trivial_ml_gate_counts_array < non_trivial_baseline_gate_counts_array).sum())
            draws = int((non_trivial_ml_gate_counts_array == non_trivial_baseline_gate_counts_array).sum())
            losses = int((non_trivial_ml_gate_counts_array > non_trivial_baseline_gate_counts_array).sum())

            head_to_head_row: dict[str, object] = {
                "method": method_label,
                "qiskit_level": f"O{qiskit_optimization_level}",
                "n_circuits": n_circuits,
                "n_circuits_nontrivial": non_trivial_circuit_count,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": wins / non_trivial_circuit_count if non_trivial_circuit_count else float("nan"),
                "draw_rate": draws / non_trivial_circuit_count if non_trivial_circuit_count else float("nan"),
                "loss_rate": losses / non_trivial_circuit_count if non_trivial_circuit_count else float("nan"),
            }

            if non_trivial_circuit_count:
                relative_reduction_array = 1.0 - non_trivial_ml_gate_counts_array / non_trivial_baseline_gate_counts_array
                head_to_head_row["mean_relative_reduction"] = float(np.mean(relative_reduction_array))
                head_to_head_row["median_relative_reduction"] = float(np.median(relative_reduction_array))
            else:
                head_to_head_row["mean_relative_reduction"] = float("nan")
                head_to_head_row["median_relative_reduction"] = float("nan")

            if n_circuits:
                absolute_reductions_array = all_baseline_gate_counts_array - all_ml_gate_counts_array
                head_to_head_row["mean_absolute_reduction"] = float(np.mean(absolute_reductions_array))
                head_to_head_row["median_absolute_reduction"] = float(np.median(absolute_reductions_array))
            else:
                head_to_head_row["mean_absolute_reduction"] = float("nan")
                head_to_head_row["median_absolute_reduction"] = float("nan")

            head_to_head_rows.append(head_to_head_row)

    return pd.DataFrame(head_to_head_rows)


def plot_gatecount_distribution(
    comparison: pd.DataFrame,
    method_columns: list[str],
    out_path: Path,
    *,
    log_scale: bool = True,
) -> Path:
    """Generates a box plot of 2-qubit gate counts across all methods.

    Args:
        comparison: The master comparison DataFrame.
        method_columns: List of optimization methods to plot.
        out_path: Destination path for the saved figure.
        log_scale: Whether to use a logarithmic y-axis.

    Returns:
        The path to the saved figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    melted_comparison_df = comparison.melt(
        id_vars=["circuit_id", "category"],
        value_vars=method_columns,
        var_name="method",
        value_name="cx",
    )
    melted_comparison_df = melted_comparison_df.dropna(subset=["cx"])
    # Drop trivial zero-2q circuits for the plot;
    melted_comparison_df = melted_comparison_df[melted_comparison_df["cx"] > 0]

    methods_present_in_data = [method_name for method_name in method_columns if method_name in melted_comparison_df["method"].unique()]
    gate_count_arrays_per_method = [
        melted_comparison_df.loc[melted_comparison_df["method"] == method_name, "cx"].values
        for method_name in methods_present_in_data
    ]

    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(methods_present_in_data) + 3), 4.5))
    ax.boxplot(gate_count_arrays_per_method, tick_labels=[_prettify(method_name) for method_name in methods_present_in_data], showfliers=True)
    ax.set_ylabel("2-qubit gate count")
    if log_scale:
        ax.set_yscale("log")
    ax.set_title("Post-optimisation 2q-gate count distribution (per circuit)")
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.4)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def plot_per_category_reduction(
    category_aggregates_df: pd.DataFrame,
    method_columns: list[str],
    out_path: Path,
    *,
    min_display_reduction: float | None = None,
) -> Path:
    """Generates a grouped bar chart showing mean reductions per category.

    When min_display_reduction is set, categories in which no plotted method
    achieves any reduction (the maximum mean reduction across methods does not
    exceed the threshold) are omitted, so the informative categories render at
    higher resolution instead of being squeezed by a long tail of flat ones.

    Args:
        category_aggregates_df: The aggregated category metrics DataFrame.
        method_columns: List of optimization methods to plot.
        out_path: Destination path for the saved figure.
        min_display_reduction: When set, categories whose best method reduction
            does not exceed this threshold are dropped from the figure (e.g. 0
            drops categories where every method achieves zero reduction). When
            None (default), every category is plotted.

    Returns:
        The path to the saved figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Optionally keep only categories where at least one plotted method reduces gates.
    displayed_category_aggregates_df = category_aggregates_df
    if min_display_reduction is not None:
        reduction_column_keys = [
            f"{method_column_name}_mean_reduction"
            for method_column_name in method_columns
            if f"{method_column_name}_mean_reduction" in category_aggregates_df.columns
        ]
        if reduction_column_keys:
            best_method_reduction_per_category = category_aggregates_df[reduction_column_keys].max(axis=1)
            displayed_category_mask = best_method_reduction_per_category > min_display_reduction
            n_dropped_categories = int((~displayed_category_mask).sum())
            if n_dropped_categories:
                dropped_category_names = category_aggregates_df.loc[~displayed_category_mask, "category"].tolist()
                logger.info(
                    "Omitting %d categories with no reduction from the figure: %s",
                    n_dropped_categories, dropped_category_names,
                )
            displayed_category_aggregates_df = category_aggregates_df[displayed_category_mask].reset_index(drop=True)

    algorithm_categories_list = displayed_category_aggregates_df["category"].tolist()
    n_methods = len(method_columns)
    if not algorithm_categories_list or n_methods == 0:
        logger.warning("No data for per-category reduction plot.")
        return out_path

    bar_x_positions = np.arange(len(algorithm_categories_list))
    bar_width = 0.8 / max(n_methods, 1)

    fig_width = max(8, 0.6 * len(algorithm_categories_list) + 2)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    for method_index, method_column_name in enumerate(method_columns):
        mean_reduction_column_key = f"{method_column_name}_mean_reduction"
        if mean_reduction_column_key not in displayed_category_aggregates_df.columns:
            continue
        mean_reduction_values_array = displayed_category_aggregates_df[mean_reduction_column_key].to_numpy()
        bar_x_offset = (method_index - (n_methods - 1) / 2) * bar_width
        ax.bar(bar_x_positions + bar_x_offset, mean_reduction_values_array, bar_width, label=_prettify(method_column_name))

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(bar_x_positions)
    # Append the number of evaluated circuits per category to each tick label.
    category_tick_labels = algorithm_categories_list
    if "n_circuits" in displayed_category_aggregates_df.columns:
        category_tick_labels = [
            f"{category_name} (n={int(circuit_count)})"
            for category_name, circuit_count in zip(
                algorithm_categories_list, displayed_category_aggregates_df["n_circuits"],
            )
        ]
    ax.set_xticklabels(category_tick_labels, rotation=60, ha="right", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylabel("Mean Relative Reduction", fontsize=13)
    ax.set_title("Categories", fontsize=15)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def _prettify(column_name: str) -> str:
    """Formats raw DataFrame column names into clean labels for plotting."""
    if column_name.startswith("baseline_cx_"):
        return "Qiskit " + column_name.replace("baseline_cx_", "")
    if column_name.startswith("ml_cx_"):
        return "ML-" + column_name.replace("ml_cx_", "")
    if column_name == "oracle_cx":
        return "Oracle"
    if column_name == "rl_cx":
        return "MQT-Predictor (RL)"
    return column_name


def compile_time_by_method(
    comparison: pd.DataFrame,
    pipelines: Mapping[str, object],
    *,
    levels: tuple[int, ...] = (0, 1, 2, 3),
) -> pd.DataFrame:
    """Summarises per-circuit compile (transpile) time by method.

    Qiskit O0..O3 use the per-level init-stage + translation time
    (baseline_time_O*); the ML pick and oracle use the chosen configuration's
    dataset compile time (elapsed_sec, surfaced as ml_time_<label> /
    oracle_time).

    Args:
        comparison: The master comparison DataFrame.
        pipelines: Trained ML pipelines (their labels name the ml_time_<label> columns).
        levels: Qiskit optimization levels to include.

    Returns:
        A DataFrame: method, mean_compile_sec, median_compile_sec, n_circuits.
    """
    method_to_time_column: dict[str, str] = {
        f"qiskit_O{optimization_level}": f"baseline_time_O{optimization_level}"
        for optimization_level in levels
    }
    for label in pipelines.keys():
        method_to_time_column[f"ml_{label}"] = f"ml_time_{label}"
    method_to_time_column["oracle"] = "oracle_time"

    compile_time_rows: list[dict[str, object]] = []
    for method_label, time_column in method_to_time_column.items():
        if time_column not in comparison.columns:
            continue
        finite_times = comparison[time_column].dropna()
        compile_time_rows.append({
            "method": method_label,
            "mean_compile_sec": float(finite_times.mean()) if len(finite_times) else float("nan"),
            "median_compile_sec": float(finite_times.median()) if len(finite_times) else float("nan"),
            "n_circuits": int(len(finite_times)),
        })
    return pd.DataFrame(compile_time_rows)


def plot_compile_time_by_method(compile_time_df: pd.DataFrame, out_path: Path) -> Path:
    """Generates a bar chart of mean per-circuit compile time per method.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_data = not compile_time_df.empty and "method" in compile_time_df.columns
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if has_data:
        methods = compile_time_df["method"].tolist()
        mean_seconds = compile_time_df["mean_compile_sec"].to_numpy()
        fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(methods) + 2), 4.5))
        ax.bar(np.arange(len(methods)), mean_seconds)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right")
        ax.set_ylabel("mean compile time per circuit (s)")
        ax.set_title("Compile time by method")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    else:
        logger.warning("No compile-time data; writing a placeholder figure.")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.set_title("Compile time by method (no data)")
        ax.text(0.5, 0.5, "no compile-time data", ha="center", va="center")
        ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def write_report(
    comparison: pd.DataFrame,
    category_aggregates_df: pd.DataFrame,
    tables_dir: Path,
) -> None:
    """Saves the generated comparison and aggregate tables.

        Args:
            comparison: The master comparison DataFrame.
            category_aggregates_df: The aggregated category metrics DataFrame.
            tables_dir: The destination directory for the CSV files.
        """
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(tables_dir / "per_circuit_gatecount.csv", index=False)
    category_aggregates_df.to_csv(tables_dir / "optimization_by_category.csv", index=False)
    logger.info("wrote %s", tables_dir / "per_circuit_gatecount.csv")
    logger.info("wrote %s", tables_dir / "optimization_by_category.csv")


def default_method_columns(pipelines: Mapping[str, object]) -> list[str]:
    """Defines the standard column ordering for the optimization report.

    Args:
        pipelines: Dictionary of trained ML pipelines.

    Returns:
        An ordered list of method column names (O0-O3, ML models, Oracle).
    """
    method_columns = [f"baseline_cx_O{optimization_level}" for optimization_level in (0, 1, 2, 3)]
    method_columns += [f"ml_cx_{label}" for label in pipelines.keys()]
    method_columns.append("oracle_cx")
    return method_columns


def figure_method_columns(pipelines: Mapping[str, object], *, include_rl: bool) -> list[str]:
    """
    Args:
        pipelines: Dictionary of trained ML pipelines.
        include_rl: Whether the RL gate-count column (rl_cx) is available in the
            frame and should be appended as a series.

    Returns:
        An ordered list of method column names (O0-O3, ML-ranker, and rl_cx when
        include_rl is True).
    """
    method_columns = [f"baseline_cx_O{optimization_level}" for optimization_level in (0, 1, 2, 3)]
    method_columns += [f"ml_cx_{label}" for label in pipelines.keys() if label != "regressor"]
    if include_rl:
        method_columns.append("rl_cx")
    return method_columns
