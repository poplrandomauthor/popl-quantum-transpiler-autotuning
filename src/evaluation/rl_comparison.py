"""Head-to-head comparison of the external RL approach (MQT-Predictor) vs ours.

A trained a reinforcement-learning agent (MQT-Predictor restricted
to our optimization passes) and exported per-circuit results. This module joins
those results against our own per-circuit comparison (restricted to the held-out
test set), recomputes every metric against our translated baseline (so the
comparison is apples-to-apples on basis), and writes one summary table plus
three figures.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.optimization_report import _prettify

logger = logging.getLogger("rl_comparison")

# Our methods, ordered, that we line up against the RL agent. Maps the per-circuit
# gate-count column to the label used in the head-to-head table.
_OUR_METHOD_LABELS = {
    "ml_cx_regressor": "ml_regressor",
    "ml_cx_ranker": "ml_ranker",
    "oracle_cx": "oracle",
}


def load_rl_results(path: Path, *, cx_column: str = "rl_final_cx") -> pd.DataFrame:
    """Loads the per-circuit RL results CSV.

    Args:
        path: Path to the RL results CSV (e.g. rl_per_circuit_gatecount.csv).
        cx_column: Which RL column to treat as the canonical 2q gate count.
            Defaults to rl_final_cx (populated for every circuit, including
            ones where the RL failed/truncated).

    Returns:
        A DataFrame with columns [circuit_id, rl_cx, rl_status].
    """
    raw_rl_results_df = pd.read_csv(path)
    if cx_column not in raw_rl_results_df.columns:
        raise KeyError(
            f"RL results at {path} lack the expected gate-count column {cx_column!r}; "
            f"available columns: {sorted(raw_rl_results_df.columns)}"
        )

    rl_results_df = pd.DataFrame(
        {
            "circuit_id": raw_rl_results_df["circuit_id"].astype(str),
            "rl_cx": pd.to_numeric(raw_rl_results_df[cx_column], errors="coerce"),
        }
    )
    if "status" in raw_rl_results_df.columns:
        rl_results_df["rl_status"] = raw_rl_results_df["status"].astype(str)
    else:
        rl_results_df["rl_status"] = "unknown"
    if "truncated" in raw_rl_results_df.columns:
        rl_results_df["rl_truncated"] = raw_rl_results_df["truncated"]
    if "elapsed_sec" in raw_rl_results_df.columns:
        rl_results_df["rl_elapsed_sec"] = pd.to_numeric(raw_rl_results_df["elapsed_sec"], errors="coerce")

    logger.info("loaded %d RL result rows from %s (rl_cx sourced from %r)", len(rl_results_df), path, cx_column)
    return rl_results_df


def build_rl_comparison(comparison: pd.DataFrame, rl_df: pd.DataFrame) -> pd.DataFrame:
    """Joins RL results onto our per-circuit comparison and recomputes metrics.

    RL results are left-merged on
    circuit_id so every test circuit is retained even if the RL export lacks
    it.

    Both RL metrics are computed against our baseline baseline_cx_O0.
      - rl_optimization_ratio = baseline_cx_O0 / rl_cx (>1 means RL improved
        on the baseline); also NaN where rl_cx == 0.
      - rl_reduction = 1 - rl_cx / baseline_cx_O0 (fractional reduction).

    Args:
        comparison: Our per-circuit comparison DataFrame (test set).
        rl_df: RL results from load_rl_results.

    Returns:
        The merged DataFrame with rl_cx, rl_status,
        rl_optimization_ratio and rl_reduction columns added.
    """
    rl_comparison_df = comparison.merge(rl_df, on="circuit_id", how="left")

    total_test_circuits = len(comparison)
    circuits_with_rl_data = int(rl_comparison_df["rl_cx"].notna().sum())
    logger.info(
        "RL comparison coverage: %d/%d test circuits have an RL gate count",
        circuits_with_rl_data,
        total_test_circuits,
    )
    if circuits_with_rl_data < total_test_circuits:
        logger.warning(
            "%d test circuits have no/NaN RL gate count after the merge",
            total_test_circuits - circuits_with_rl_data,
        )

    baseline_gate_count = rl_comparison_df["baseline_cx_O0"]
    is_non_trivial = baseline_gate_count > 0

    optimization_ratio = baseline_gate_count / rl_comparison_df["rl_cx"]
    rl_comparison_df["rl_optimization_ratio"] = optimization_ratio.where(
        is_non_trivial & (rl_comparison_df["rl_cx"] > 0)
    )

    fractional_reduction = 1.0 - rl_comparison_df["rl_cx"] / baseline_gate_count
    rl_comparison_df["rl_reduction"] = fractional_reduction.where(is_non_trivial)

    return rl_comparison_df


def _optimization_ratio_stats(baseline_array: np.ndarray, gate_count_array: np.ndarray) -> tuple[float, float]:
    """Mean/median of baseline/gate_count, dropping non-finite entries (count==0)."""
    if not len(baseline_array):
        return float("nan"), float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_array = baseline_array / gate_count_array
    ratio_array = ratio_array[np.isfinite(ratio_array)]
    if not len(ratio_array):
        return float("nan"), float("nan")
    return float(np.mean(ratio_array)), float(np.median(ratio_array))


def _fractional_reduction_stats(baseline_array: np.ndarray, gate_count_array: np.ndarray) -> tuple[float, float]:
    """Mean/median of 1 - gate_count/baseline."""
    if not len(baseline_array):
        return float("nan"), float("nan")
    reduction_array = 1.0 - gate_count_array / baseline_array
    return float(np.mean(reduction_array)), float(np.median(reduction_array))


def head_to_head_vs_rl(rl_comparison: pd.DataFrame, our_method_columns: list[str]) -> pd.DataFrame:
    """Per-method win/draw/loss and reduction statistics vs the RL agent.

    Mirrors optimization_report.head_to_head_vs_qiskit but each row pits one
    of our methods against the RL agent. Wins/draws/losses and the relative
    metrics are computed over non-trivial circuits (baseline_cx_O0 > 0);
    absolute reductions are computed over all comparable circuits. All reductions/ratios are relative to
    baseline_cx_O0 (our baseline).

    Args:
        rl_comparison: Output of build_rl_comparison.
        our_method_columns: Our gate-count columns to compare (e.g.
            ["ml_cx_regressor", "ml_cx_ranker", "oracle_cx"]).

    Returns:
        A DataFrame, one row per our-method, with win/draw/loss counts and rates,
        plus our/RL optimization-ratio, relative-reduction and absolute-reduction
        aggregates.
    """
    baseline_column = "baseline_cx_O0"
    head_to_head_rows: list[dict[str, object]] = []

    if "rl_cx" not in rl_comparison.columns or baseline_column not in rl_comparison.columns:
        logger.warning("rl_comparison missing rl_cx or %s; head-to-head skipped.", baseline_column)
        return pd.DataFrame(head_to_head_rows)

    for our_method_column in our_method_columns:
        if our_method_column not in rl_comparison.columns:
            continue

        comparable_circuits_df = rl_comparison[[our_method_column, "rl_cx", baseline_column]].dropna()
        n_circuits = len(comparable_circuits_df)

        non_trivial_circuits_df = comparable_circuits_df[comparable_circuits_df[baseline_column] > 0]
        non_trivial_circuit_count = len(non_trivial_circuits_df)

        our_gate_counts = non_trivial_circuits_df[our_method_column].to_numpy()
        rl_gate_counts = non_trivial_circuits_df["rl_cx"].to_numpy()
        baseline_gate_counts = non_trivial_circuits_df[baseline_column].to_numpy()

        wins = int((our_gate_counts < rl_gate_counts).sum())
        draws = int((our_gate_counts == rl_gate_counts).sum())
        losses = int((our_gate_counts > rl_gate_counts).sum())

        head_to_head_row: dict[str, object] = {
            "method": _OUR_METHOD_LABELS.get(our_method_column, our_method_column),
            "n_circuits": n_circuits,
            "n_circuits_nontrivial": non_trivial_circuit_count,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": wins / non_trivial_circuit_count if non_trivial_circuit_count else float("nan"),
            "draw_rate": draws / non_trivial_circuit_count if non_trivial_circuit_count else float("nan"),
            "loss_rate": losses / non_trivial_circuit_count if non_trivial_circuit_count else float("nan"),
        }

        our_mean_ratio, our_median_ratio = _optimization_ratio_stats(baseline_gate_counts, our_gate_counts)
        rl_mean_ratio, rl_median_ratio = _optimization_ratio_stats(baseline_gate_counts, rl_gate_counts)
        head_to_head_row["our_mean_optimization_ratio"] = our_mean_ratio
        head_to_head_row["rl_mean_optimization_ratio"] = rl_mean_ratio
        head_to_head_row["our_median_optimization_ratio"] = our_median_ratio
        head_to_head_row["rl_median_optimization_ratio"] = rl_median_ratio

        our_mean_reduction, our_median_reduction = _fractional_reduction_stats(baseline_gate_counts, our_gate_counts)
        rl_mean_reduction, rl_median_reduction = _fractional_reduction_stats(baseline_gate_counts, rl_gate_counts)
        head_to_head_row["our_mean_relative_reduction"] = our_mean_reduction
        head_to_head_row["rl_mean_relative_reduction"] = rl_mean_reduction
        head_to_head_row["our_median_relative_reduction"] = our_median_reduction
        head_to_head_row["rl_median_relative_reduction"] = rl_median_reduction

        all_our_gate_counts = comparable_circuits_df[our_method_column].to_numpy()
        all_rl_gate_counts = comparable_circuits_df["rl_cx"].to_numpy()
        all_baseline_gate_counts = comparable_circuits_df[baseline_column].to_numpy()
        if n_circuits:
            head_to_head_row["our_mean_absolute_reduction"] = float(np.mean(all_baseline_gate_counts - all_our_gate_counts))
            head_to_head_row["rl_mean_absolute_reduction"] = float(np.mean(all_baseline_gate_counts - all_rl_gate_counts))
        else:
            head_to_head_row["our_mean_absolute_reduction"] = float("nan")
            head_to_head_row["rl_mean_absolute_reduction"] = float("nan")

        head_to_head_rows.append(head_to_head_row)

    return pd.DataFrame(head_to_head_rows)


def plot_rl_vs_ours_scatter(
    rl_comparison: pd.DataFrame,
    our_method_column: str,
    out_path: Path,
    *,
    log_scale: bool = True,
) -> Path:
    """Per-circuit scatter of our method's 2q count (x) vs the RL agent's (y).

    A y = x reference diagonal is drawn; points above it are circuits where
    our method produced fewer 2q gates than RL (we win). Circuits with a zero 2q
    count on either axis are dropped (undefined on a log scale).

    Args:
        rl_comparison: Output of build_rl_comparison.
        our_method_column: Our gate-count column for the x-axis (e.g. ml_cx_regressor).
        out_path: Destination path for the saved figure.
        log_scale: Whether to use log-log axes.

    Returns:
        The path to the saved figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scatter_df = rl_comparison[[our_method_column, "rl_cx"]].dropna()
    scatter_df = scatter_df[(scatter_df[our_method_column] > 0) & (scatter_df["rl_cx"] > 0)]
    our_gate_counts = scatter_df[our_method_column].to_numpy()
    rl_gate_counts = scatter_df["rl_cx"].to_numpy()

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(our_gate_counts, rl_gate_counts, s=14, alpha=0.5, edgecolors="none")
    if len(our_gate_counts):
        diagonal_low = float(min(our_gate_counts.min(), rl_gate_counts.min()))
        diagonal_high = float(max(our_gate_counts.max(), rl_gate_counts.max()))
        ax.plot([diagonal_low, diagonal_high], [diagonal_low, diagonal_high],
                color="black", lw=0.8, linestyle="--", label="y = x")
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(f"{_prettify(our_method_column)} 2q-gate count")
    ax.set_ylabel("MQT-Predictor (RL) 2q-gate count")
    ax.set_title("Per-circuit 2q-gate count: ours vs RL\n(points above y = x: we win)")
    ax.grid(which="both", linestyle=":", alpha=0.4)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def write_rl_comparison_report(
    rl_comparison: pd.DataFrame,
    our_method_columns: list[str],
    tables_dir: Path,
    figures_dir: Path,
) -> dict[str, Path]:
    """Writes the RL-vs-ours table(s) and figure; returns artefact paths.

    Produces:
      - tables/mqt_predictor_comparison.csv  (per-circuit, both metrics)
      - tables/headtohead_vs_rl.csv          (per-method win/draw/loss summary)
      - figures/rl_vs_ours_scatter.png

    The per-category reduction and gate-count distribution are now rendered as
    the main evaluation figures (with the RL agent folded in) by run_evaluation,
    so this writer no longer emits rl_-prefixed duplicates of them.

    Args:
        rl_comparison: Output of build_rl_comparison.
        our_method_columns: Our gate-count columns to compare against RL.
        tables_dir: Destination directory for CSV tables.
        figures_dir: Destination directory for figures.

    Returns:
        A dictionary mapping artefact names to their output file paths.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    per_circuit_columns = [
        column_name
        for column_name in (
            "circuit_id", "category", "baseline_2q_gate_count",
            "ml_cx_regressor", "ml_ratio_regressor",
            "ml_cx_ranker", "ml_ratio_ranker",
            "oracle_cx", "oracle_ratio",
            "rl_cx", "rl_status", "rl_optimization_ratio", "rl_reduction",
        )
        if column_name in rl_comparison.columns
    ]
    per_circuit_path = tables_dir / "mqt_predictor_comparison.csv"
    rl_comparison[per_circuit_columns].to_csv(per_circuit_path, index=False)
    logger.info("wrote %s", per_circuit_path)

    head_to_head_df = head_to_head_vs_rl(rl_comparison, our_method_columns)
    head_to_head_path = tables_dir / "headtohead_vs_rl.csv"
    head_to_head_df.to_csv(head_to_head_path, index=False)
    logger.info("wrote %s", head_to_head_path)

    artefacts: dict[str, Path] = {
        "mqt_predictor_comparison": per_circuit_path,
        "headtohead_vs_rl": head_to_head_path,
    }

    scatter_method_column = (
        "ml_cx_regressor" if "ml_cx_regressor" in rl_comparison.columns
        else next((column for column in our_method_columns if column in rl_comparison.columns), None)
    )
    if scatter_method_column is not None:
        artefacts["rl_vs_ours_scatter"] = plot_rl_vs_ours_scatter(
            rl_comparison, scatter_method_column, figures_dir / "rl_vs_ours_scatter.png",
        )

    return artefacts
