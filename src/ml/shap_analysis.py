"""SHAP (SHapley Additive exPlanations) analysis for the machine learning pipeline.

This module provides tools to interpret the trained models by computing feature
importance and interaction effects. It generates global summaries, per-group
importance charts, and cross-group interaction heatmaps. It can analyze an
already-tuned pipeline (preferred to ensure consistency with reported metrics)
or train a standalone XGBoost regressor from scratch via the CLI.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ml.ml_pipeline import ID_COLS, META_COLS
from transpiler.pass_manager_builder import CustomPassManagerBuilder

logger = logging.getLogger("shap_analysis")

# Metadata columns that must be excluded from the machine learning feature set.
# Single source of truth: reuse ml_pipeline's ID + META columns so the standalone
# SHAP CLI cannot diverge (e.g. leak compile-time columns optimize_sec /
# translate_sec, which META_COLS already excludes) from the main pipeline.
_META_COLS = set(ID_COLS) | set(META_COLS)
_TARGET = "optimization_ratio"


@dataclass
class PreparedData:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    circuit_features: list[str]
    config_features: list[str]


def load_and_prepare(csv_path: Path, keep_trivial: bool = False) -> PreparedData:
    """Loads the dataset and prepares the feature matrices.

        Filters out failed transpilation runs and circuits that lack an optimization
        signal. Casts boolean features to integers to ensure compatibility with
        tree-based models and the SHAP library.

        Args:
            csv_path: Path to the generated dataset CSV.
            keep_trivial: Whether to retain circuits with a baseline gate count of zero.

        Returns:
            A PreparedData object containing the separated features, targets, and groups.
    """
    df = pd.read_csv(csv_path)

    # Keep only successful rows with a usable ratio.
    n_rows_before_filtering = len(df)
    df = df[df["status"] == "ok"].copy()
    df = df[df[_TARGET].notna()]
    if not keep_trivial:
        # baseline_2q_gate_count == 0 (single-qubit circuits) carry no optimization signal.
        df = df[df["baseline_2q_gate_count"] > 0]
    logger.info("Rows: %d -> %d after filtering (status=ok, ratio!=NaN)", n_rows_before_filtering, len(df))
    if df.empty:
        raise SystemExit("No usable rows after filtering. Check --input.")

    config_features = sorted(CustomPassManagerBuilder.PASS_MAP.keys())
    missing_config_columns = [column_name for column_name in config_features if column_name not in df.columns]
    if missing_config_columns:
        raise SystemExit(f"Config columns missing from CSV: {missing_config_columns}")

    circuit_features = [
        column_name for column_name in df.columns
        if column_name not in _META_COLS and column_name != _TARGET and column_name not in config_features
    ]

    # Cast booleans -> ints so tree models and SHAP get clean numeric inputs.
    for column_name in config_features:
        df[column_name] = df[column_name].astype(bool).astype(np.int8)
    for column_name in circuit_features:
        if df[column_name].dtype == bool:
            df[column_name] = df[column_name].astype(np.int8)

    explanatory_variables_matrix = df[circuit_features + config_features].astype(float)
    target_optimization_ratios = df[_TARGET].astype(float)
    circuit_group_identifiers = df["circuit_id"].astype(str)

    logger.info(
        "Features: %d circuit, %d config (total %d), n=%d",
        len(circuit_features), len(config_features),
        explanatory_variables_matrix.shape[1], len(explanatory_variables_matrix),
    )
    return PreparedData(
        X=explanatory_variables_matrix,
        y=target_optimization_ratios,
        groups=circuit_group_identifiers,
        circuit_features=circuit_features,
        config_features=config_features,
    )


def train_model(data: PreparedData, seed: int = 0):
    """Trains a default XGBoost regressor for standalone CLI analysis.

        This acts as a quick diagnostic tool. For official evaluation metrics,
        we rely on the tuned pipelines instead of this default model.

        Args:
            data: The prepared training data.
            seed: Random seed for model reproducibility.

        Returns:
            A tuple containing the fitted model and a dictionary of cross-validation metrics.
    """
    from sklearn.model_selection import GroupKFold, cross_val_score
    import xgboost as xgb

    n_groups = data.groups.nunique()
    n_splits = min(5, max(2, n_groups))
    model = xgb.XGBRegressor(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.0,
        random_state=seed,
        tree_method="hist",
        n_jobs=-1,
    )
    if n_groups >= 2:
        group_kfold = GroupKFold(n_splits=n_splits)
        cv_r2_scores = cross_val_score(model, data.X, data.y, groups=data.groups, cv=group_kfold, scoring="r2")
        logger.info("GroupKFold(n=%d) R^2: mean=%.3f, per-fold=%s",
                    n_splits, float(np.mean(cv_r2_scores)), np.round(cv_r2_scores, 3).tolist())
    else:
        logger.warning("Only %d group(s); skipping grouped CV.", n_groups)
        cv_r2_scores = np.array([np.nan])

    model.fit(data.X, data.y)
    return model, {"cv_r2_mean": float(np.nanmean(cv_r2_scores)),
                   "cv_r2_folds": cv_r2_scores.tolist()}


def _save_fig(fig, path: Path):
    """Creates parent directories if needed and saves a matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    logger.info("wrote %s", path)


def _feature_importance_table(shap_value_matrix, feature_names, config_features):
    """Builds a sorted mean |SHAP| importance table tagged by feature group.

    Args:
        shap_value_matrix: Per-row SHAP values, shape (n_rows, n_features).
        feature_names: Column names aligned with the SHAP matrix.
        config_features: Feature names belonging to the 'config' group; the rest
            are tagged 'circuit'.

    Returns:
        A DataFrame with 'feature', 'mean_abs_shap', 'group', sorted descending.
    """
    mean_absolute_shap_per_feature = np.abs(shap_value_matrix).mean(axis=0)
    feature_importance_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_absolute_shap_per_feature})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    feature_importance_df["group"] = np.where(
        feature_importance_df["feature"].isin(config_features), "config", "circuit",
    )
    return feature_importance_df


def _plot_top_group_features(feature_importance_df, group_name: str, top_k: int, out_path: Path):
    """Saves a horizontal bar chart of the top-K features within a single group."""
    import matplotlib.pyplot as plt

    top_features_in_group = feature_importance_df[feature_importance_df["group"] == group_name].head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(top_features_in_group))))
    ax.barh(top_features_in_group["feature"], top_features_in_group["mean_abs_shap"],
            color="#4C78A8" if group_name == "circuit" else "#F58518")
    ax.set_xlabel("mean |SHAP|")
    ax.set_title(f"Top {len(top_features_in_group)} {group_name} features")
    _save_fig(fig, out_path)
    plt.close(fig)


def _plot_group_beeswarm(shap_value_matrix, feature_value_matrix, feature_names,
                         config_features, group_name: str, max_display: int, out_path: Path):
    """Saves a SHAP beeswarm restricted to one feature group (circuit or config).

    Reuses the already-computed per-row SHAP grid, sliced to the group's columns,
    so no SHAP values are recomputed.
    _plot_top_group_features: same feature group, per-row value distribution
    instead of the mean |SHAP|.

    Args:
        shap_value_matrix: Per-row SHAP values, shape (n_rows, n_features).
        feature_value_matrix: DataFrame of feature values aligned row-for-row and
            column-for-column with shap_value_matrix / feature_names.
        feature_names: Column names aligned with the SHAP matrix.
        config_features: Feature names belonging to the 'config' group; the rest
            are tagged 'circuit'.
        group_name: Either 'circuit' or 'config' — selects which features to show.
        max_display: Maximum number of top features to display in the beeswarm.
        out_path: Destination path for the saved figure.
    """
    import matplotlib.pyplot as plt
    import shap

    config_feature_set = set(config_features)
    group_column_indices = [
        index for index, name in enumerate(feature_names)
        if (name in config_feature_set) == (group_name == "config")
    ]
    group_feature_names = [feature_names[index] for index in group_column_indices]
    group_shap_values = shap_value_matrix[:, group_column_indices]
    group_feature_values = feature_value_matrix[group_feature_names]

    plt.figure()
    shap.summary_plot(group_shap_values, group_feature_values,
                      show=False, max_display=max_display)
    _save_fig(plt.gcf(), out_path)
    plt.close("all")


def run_shap(model, data: PreparedData, outdir: Path, top_k: int = 10,
             max_interaction_samples: int = 500,
             class_fn: Callable[[str], str] | None = None):
    """Generates all SHAP visualizations and importance metrics.

        Calculates SHAP values to determine feature importance, distinguishing between
        circuit-level and configuration-level features. Computes interaction values
        to reveal how specific configurations affect specific circuit types.

        Args:
            model: The trained XGBoost model.
            data: The prepared feature data.
            outdir: Directory to save the resulting CSVs and PNGs.
            top_k: Number of top features/interactions to highlight in charts.
            max_interaction_samples: Subsample size limit to cap the heavy O(N * P^2) interaction compute cost.
            class_fn: Optional callable mapping a circuit_id to its algorithm class.
                When provided, per-circuit-class stratified top-feature bars are
                written under outdir/by_circuit_class/<class>/, reusing the global
                model's per-row SHAP grid restricted to that class's rows.

        Returns:
            A tuple containing the feature importance DataFrame and the interaction pairs DataFrame.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    outdir.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(data.X)                            # shap.Explanation
    shap_value_matrix = shap_values.values                     # (n_rows, n_features)

    feature_names = list(data.X.columns)
    feature_importance_df = _feature_importance_table(shap_value_matrix, feature_names, data.config_features)
    feature_importance_df.to_csv(outdir / "feature_importance.csv", index=False)

    # global beeswarm
    plt.figure()
    shap.summary_plot(shap_value_matrix, data.X, show=False, max_display=20)
    _save_fig(plt.gcf(), outdir / "summary_beeswarm.png")
    plt.close("all")

    # global bar
    plt.figure()
    shap.summary_plot(shap_value_matrix, data.X, plot_type="bar", show=False, max_display=20)
    _save_fig(plt.gcf(), outdir / "summary_bar.png")
    plt.close("all")

    # per-group totals
    group_total_importance = feature_importance_df.groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(4, 3))
    group_total_importance.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_ylabel(r"$\sum$ mean |SHAP|")
    ax.set_title("Aggregated importance by group")
    _save_fig(fig, outdir / "group_importance.png")
    plt.close(fig)

    # top-K per group bar charts
    for group_name in ("circuit", "config"):
        _plot_top_group_features(feature_importance_df, group_name, top_k, outdir / f"top_{group_name}_features.png")

    # Per-circuit-class stratified top-feature bars. We reuse the global model's
    # already-computed per-row SHAP grid and simply restrict it to each algorithm
    # class's rows: SHAP values are per-row and dataset-independent, so subsetting
    # the grid is equivalent to re-explaining only that class's circuits, at no
    # extra compute cost.
    if class_fn is not None:
        circuit_class_labels = np.array([class_fn(circuit_id) for circuit_id in data.groups])
        for circuit_class in pd.unique(circuit_class_labels):
            class_row_mask = circuit_class_labels == circuit_class
            class_shap_values = shap_value_matrix[class_row_mask]
            class_feature_values = data.X.iloc[np.where(class_row_mask)[0]]
            class_feature_importance_df = _feature_importance_table(
                class_shap_values, feature_names, data.config_features,
            )
            class_outdir = outdir / "by_circuit_class" / str(circuit_class)
            for group_name in ("circuit", "config"):
                _plot_top_group_features(
                    class_feature_importance_df, group_name, top_k,
                    class_outdir / f"top_{group_name}_features.png",
                )
                # Beeswarm companion: same feature group, per-row SHAP distribution.
                _plot_group_beeswarm(
                    class_shap_values, class_feature_values, feature_names,
                    data.config_features, group_name, top_k,
                    class_outdir / f"beeswarm_{group_name}_features.png",
                )

    # interactions (subsampled because of O(n_rows * n_features^2))
    n_total_rows = len(data.X)
    if n_total_rows > max_interaction_samples:
        rng = np.random.default_rng(0)
        interaction_sample_indexes = rng.choice(n_total_rows, size=max_interaction_samples, replace=False)
        interaction_subsample_matrix = data.X.iloc[interaction_sample_indexes]
    else:
        interaction_subsample_matrix = data.X
    logger.info("Computing SHAP interactions on %d rows x %d features",
                len(interaction_subsample_matrix), interaction_subsample_matrix.shape[1])
    shap_interaction_tensor = explainer.shap_interaction_values(interaction_subsample_matrix)  # (m, p, p)
    mean_absolute_interaction_matrix = np.abs(shap_interaction_tensor).mean(axis=0)            # (p, p)
    # Off-diagonal only for pair ranking.
    np.fill_diagonal(mean_absolute_interaction_matrix, 0.0)

    interaction_matrix_df = pd.DataFrame(mean_absolute_interaction_matrix, index=feature_names, columns=feature_names)
    interaction_matrix_df.to_csv(outdir / "interaction_matrix.csv")

    # Long-form ranking of circuit x config pairs.
    pair_rows = []
    config_feature_set = set(data.config_features)
    for index_a, feature_a_name in enumerate(feature_names):
        for index_b, feature_b_name in enumerate(feature_names):
            if index_b <= index_a:
                continue
            group_a = "config" if feature_a_name in config_feature_set else "circuit"
            group_b = "config" if feature_b_name in config_feature_set else "circuit"
            pair_rows.append({
                "feature_a": feature_a_name, "feature_b": feature_b_name,
                "group_a": group_a, "group_b": group_b,
                # shap_interaction_values splits interaction symmetrically,
                # so the pair contribution is 2 * off-diagonal entry.
                "mean_abs_interaction": 2.0 * mean_absolute_interaction_matrix[index_a, index_b],
                "cross_group": group_a != group_b,
            })
    interaction_pairs_df = pd.DataFrame(pair_rows).sort_values("mean_abs_interaction", ascending=False)
    interaction_pairs_df.to_csv(outdir / "interaction_pairs.csv", index=False)

    top_cross_group_pairs = interaction_pairs_df[interaction_pairs_df["cross_group"]].head(top_k).iloc[::-1]
    if not top_cross_group_pairs.empty:
        fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(top_cross_group_pairs))))
        pair_labels = top_cross_group_pairs["feature_a"] + " x " + top_cross_group_pairs["feature_b"]
        ax.barh(pair_labels, top_cross_group_pairs["mean_abs_interaction"], color="#54A24B")
        ax.set_xlabel("mean |SHAP interaction|")
        ax.set_title(f"Top {len(top_cross_group_pairs)} circuit x config interactions")
        _save_fig(fig, outdir / "top_cross_interactions.png")
        plt.close(fig)

    # heatmap restricted to top features per group, to keep it readable
    top_circuit_features = feature_importance_df[feature_importance_df["group"] == "circuit"].head(top_k)["feature"].tolist()
    top_config_features = feature_importance_df[feature_importance_df["group"] == "config"].head(top_k)["feature"].tolist()
    cross_interaction_submatrix = interaction_matrix_df.loc[top_circuit_features, top_config_features]
    # Double to represent pair contribution, instead of interaction of only one element
    cross_interaction_submatrix = 2.0 * cross_interaction_submatrix
    fig, ax = plt.subplots(figsize=(1.2 + 0.45 * len(top_config_features),
                                    1.2 + 0.35 * len(top_circuit_features)))
    im = ax.imshow(cross_interaction_submatrix.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(top_config_features)))
    ax.set_xticklabels(top_config_features, rotation=60, ha="right")
    ax.set_yticks(range(len(top_circuit_features)))
    ax.set_yticklabels(top_circuit_features)
    ax.set_title("Cross-group interaction (mean |SHAP interaction|)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save_fig(fig, outdir / "cross_interaction_heatmap.png")
    plt.close(fig)

    return feature_importance_df, interaction_pairs_df


def prepared_from_pipeline(pipeline) -> PreparedData:
    """Converts a pipeline's DatasetSplit directly into PreparedData.

    Reusing the exact data structure from the pipeline prevents discrepancies
    that might occur if the CSV were re-read from disk.

    Args:
        pipeline: The trained pipeline object.

    Returns:
        A PreparedData object matching the pipeline's training data.
    """
    split = pipeline.split
    df = split.df
    explanatory_variables_matrix = df[split.feature_cols + split.config_cols].astype(float)
    target_optimization_ratios = df[_TARGET].astype(float)
    circuit_group_identifiers = df["circuit_id"].astype(str)
    return PreparedData(
        X=explanatory_variables_matrix,
        y=target_optimization_ratios,
        groups=circuit_group_identifiers,
        circuit_features=list(split.feature_cols),
        config_features=list(split.config_cols),
    )


def shap_on_pipeline(pipeline, outdir: Path, top_k: int = 10,
                     max_interaction_samples: int = 500,
                     class_fn: Callable[[str], str] | None = None):
    """Runs SHAP analysis directly on a fully tuned and fitted pipeline.

    This guarantees that the generated interpretations exactly match the model
    reported in the evaluation metrics.

    Args:
        pipeline: The tuned and fitted machine learning pipeline.
        outdir: Directory to save the output files.
        top_k: Number of top features to display in interaction charts.
        max_interaction_samples: Subsample limit for interaction calculations.
        class_fn: Optional callable mapping a circuit_id to its algorithm class,
            forwarded to run_shap to emit per-circuit-class stratified top-feature bars.

    Returns:
        A tuple containing the feature importance DataFrame and interaction pairs DataFrame.
    """
    if getattr(pipeline, "model", None) is None:
        raise RuntimeError(
            "pipeline.model is None — call pipeline.tune() and .fit_best() first."
        )
    prepared_data = prepared_from_pipeline(pipeline)
    return run_shap(
        pipeline.model, prepared_data, Path(outdir),
        top_k=top_k,
        max_interaction_samples=max_interaction_samples,
        class_fn=class_fn,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running a standalone SHAP analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Generated dataset CSV")
    parser.add_argument("--outdir", type=Path,
                        default=Path("results/figures/shap"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--interaction-samples", type=int, default=500,
                        help="Subsample for O(n*p^2) SHAP interactions")
    parser.add_argument("--keep-trivial", action="store_true",
                        help="Keep rows where baseline_2q_gate_count == 0 (ratio forced to 1.0)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    prepared_data = load_and_prepare(args.input, keep_trivial=args.keep_trivial)
    model, metrics = train_model(prepared_data, seed=args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    feature_importance_df, interaction_pairs_df = run_shap(
        model, prepared_data, args.outdir,
        top_k=args.top_k,
        max_interaction_samples=args.interaction_samples,
    )
    logger.info("Top-5 features:\n%s", feature_importance_df.head(5).to_string(index=False))
    top_cross_group_pairs = interaction_pairs_df[interaction_pairs_df["cross_group"]].head(5)
    logger.info("Top-5 cross-group interactions:\n%s", top_cross_group_pairs.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
