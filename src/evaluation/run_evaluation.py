"""Evaluation orchestrator for the machine learning pipeline.

This script runs the entire evaluation end-to-end. It handles loading data,
creating stratified train/test splits, tuning hyperparameters, and fitting models.
Finally, it generates all reports and accuracy metrics based exclusively on the
held-out test set to ensure unbiased results. The SHAP feature-importance
visualizations are the one exception: they are computed on the training split,
because SHAP attributions describe the fitted model itself rather than its
generalization to unseen circuits.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from evaluation import optimization_report, rl_comparison, subgroups
from evaluation.optimization_report import algorithm_class
from ml.ml_pipeline import (
    RankerPipeline,
    RegressionPipeline,
    evaluate_cv,
    load_dataset,
    train_test_split_by_groups,
)

logger = logging.getLogger("run_evaluation")


def _build_pipelines(
    split,
    *,
    models: tuple[str, ...],
    n_splits: int,
    n_trials: int,
    seed: int,
) -> dict[str, object]:
    """Instantiates, tunes, and fits the selected machine learning pipelines.

    Args:
        split: The training dataset split.
        models: A tuple of model names to run (e.g., 'regressor', 'ranker').
        n_splits: Number of cross-validation folds.
        n_trials: Number of hyperparameter tuning trials.
        seed: Random seed for reproducibility.

    Returns:
        A dictionary mapping model labels to their fitted pipeline objects.
    """
    pipelines: dict[str, object] = {}
    for model_name in models:
        if model_name == "regressor":
            logger.info("Tuning regressor (%d trials, %d-fold)...", n_trials, n_splits)
            pipeline: object = RegressionPipeline(split, n_splits=n_splits, seed=seed)
            pipeline.tune(n_trials=n_trials)
            pipeline.fit_best()
        elif model_name == "ranker":
            logger.info("Tuning ranker (%d trials, %d-fold)...", n_trials, n_splits)
            pipeline = RankerPipeline(split, n_splits=n_splits, seed=seed)
            pipeline.tune(n_trials=n_trials)
            pipeline.fit_best()
        else:
            raise ValueError(f"Unknown model name: {model_name!r}")
        pipelines[model_name] = pipeline
    return pipelines


def _accuracy_summary(pipelines: Mapping[str, object]) -> pd.DataFrame:
    """Generates a summary dataframe of cross-validation metrics per model.

    RMSE is left blank for the ranker. The ranker predicts NDCG
    relevance scores rather than optimization-ratio units, making RMSE incomparable to the regressor.

    Args:
        pipelines: A dictionary mapping model labels to fitted pipeline objects.

    Returns:
        A DataFrame containing the evaluation metrics for each model.
    """
    accuracy_rows = []
    for label, pipeline in pipelines.items():
        metrics = evaluate_cv(pipeline)
        metrics = {"model": label, **metrics}
        accuracy_rows.append(metrics)
    return pd.DataFrame(accuracy_rows).set_index("model").reset_index()


def run_evaluation(
    input_csv: Path,
    qasm_dir: Path,
    outdir: Path,
    *,
    models: tuple[str, ...] = ("regressor", "ranker"),
    n_trials: int = 30,
    n_splits: int = 5,
    seed: int = 42,
    test_size: float = 0.2,
    baselines_path: Path | None = None,
    rl_results: Path | None = None,
    skip_shap: bool = False,
    shap_top_k: int = 10,
    shap_interaction_samples: int = 500,
) -> dict[str, Path]:
    """Executes the complete evaluation workflow.

    Args:
        input_csv: Path to the generated dataset CSV.
        qasm_dir: Path to the directory containing raw QASM files.
        outdir: Root directory for saving outputs (tables, figures, models).
        models: Tuple specifying which pipelines to evaluate.
        n_trials: Number of tuning trials per pipeline.
        n_splits: Number of CV folds.
        seed: Random seed for splitting and tuning.
        test_size: Fraction of circuits to hold out for the test set.
        baselines_path: Path to pre-computed Qiskit baselines.
        rl_results: Optional per-circuit RL results CSV (MQT-Predictor) to
            compare against on the test set; the RL comparison is skipped when
            this is None or the file is missing.
        skip_shap: If True, skips the expensive SHAP value computation.
        shap_top_k: Number of top features to include in SHAP plots.
        shap_interaction_samples: Number of samples for SHAP interactions.

    Returns:
        A dictionary mapping artefact names to their output file paths.
        This is primarily used so downstream tests can assert on specific files.
    """
    tables = outdir / "tables"
    figures = outdir / "figures"
    models_dir = outdir / "models"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    dataset_generation_df = pd.read_csv(input_csv)
    logger.info("Loaded generated dataset: %d rows, %d circuits.",
                len(dataset_generation_df), dataset_generation_df["circuit_id"].nunique())
    split = load_dataset(str(input_csv))
    logger.info(
        "Filtered for ML: %d rows, %d circuits, %d features, %d config cols.",
        len(split.df), split.df["circuit_id"].nunique(),
        len(split.feature_cols), len(split.config_cols),
    )

    # Create a group-aware holdout set stratified by algorithm class.
    # Optuna tuning and model fitting must only see the training data.
    # If they share the same GroupKFold partition used for reporting,
    # the resulting metrics will have selection bias.
    unique_circuits = pd.unique(split.groups)
    stratification_labels = np.array([algorithm_class(circuit_id) for circuit_id in unique_circuits]) if test_size > 0 else None
    train_split, test_split = train_test_split_by_groups(
        split, test_size=test_size, seed=seed, stratify=stratification_labels,
    )
    n_train_circuits = pd.unique(train_split.groups).shape[0]
    n_test_circuits = pd.unique(test_split.groups).shape[0]
    if test_size > 0:
        logger.info(
            "Holdout: train %d circuits / %d rows  |  test %d circuits / %d rows.",
            n_train_circuits, len(train_split.df), n_test_circuits, len(test_split.df),
        )
        # Persist the test set for reproducibility / inspection.
        test_circuits_df = pd.DataFrame({
            "circuit_id": pd.unique(test_split.groups),
        })
        test_circuits_df["category"] = test_circuits_df["circuit_id"].map(algorithm_class)
        test_circuits_df.to_csv(tables / "test_circuits.csv", index=False)
        logger.info("wrote %s", tables / "test_circuits.csv")
    else:
        logger.warning(
            "test_size=0: evaluating on the same data used for tuning. "
            "Reported metrics will be selection-biased."
        )

    pipelines = _build_pipelines(
        train_split, models=models, n_splits=n_splits,
        n_trials=n_trials, seed=seed,
    )
    for label, pipeline in pipelines.items():
        if test_size > 0:
            pipeline.test_split = test_split
        pipeline.save(models_dir, label)

    baselines_path = baselines_path or (tables / "qiskit_baselines.csv")
    if not baselines_path.exists():
        raise FileNotFoundError(
            f"Missing Qiskit baselines at {baselines_path}. "
            "Please pre-compute them using the bash script or Makefile before running evaluation."
        )
    qiskit_baselines_df = optimization_report.load_qiskit_baselines(baselines_path)

    # Restrict downstream comparisons to test circuits when a holdout is in
    # play, so per-circuit/category/head-to-head reports are honest.
    if test_size > 0:
        test_circuit_ids = set(pd.unique(test_split.groups))
        dataset_generation_for_report = dataset_generation_df[dataset_generation_df["circuit_id"].isin(test_circuit_ids)].copy()
        qiskit_baselines_for_report = qiskit_baselines_df[qiskit_baselines_df["circuit_id"].isin(test_circuit_ids)].copy()
    else:
        dataset_generation_for_report = dataset_generation_df
        qiskit_baselines_for_report = qiskit_baselines_df

    accuracy_summary_df = _accuracy_summary(pipelines)
    (tables / "accuracy_summary.csv").write_text(accuracy_summary_df.to_csv(index=False))
    logger.info("wrote %s", tables / "accuracy_summary.csv")

    comparison = optimization_report.build_comparison(dataset_generation_for_report, qiskit_baselines_for_report, pipelines)

    # Tables keep the full method set (Qiskit O0-O3, both ML models, Oracle).
    table_method_columns = optimization_report.default_method_columns(pipelines)
    category_aggregates_df = optimization_report.aggregate_by_category(comparison, table_method_columns)
    optimization_report.write_report(comparison, category_aggregates_df, tables)
    head_to_head_df = optimization_report.head_to_head_vs_qiskit(comparison, pipelines)
    head_to_head_df.to_csv(tables / "headtohead_vs_qiskit.csv", index=False)
    logger.info("wrote %s", tables / "headtohead_vs_qiskit.csv")

    compile_time_df = optimization_report.compile_time_by_method(comparison, pipelines)
    compile_time_df.to_csv(tables / "compile_time_by_method.csv", index=False)
    logger.info("wrote %s", tables / "compile_time_by_method.csv")

    # Build the RL-merged frame up front so the main figures can fold in the
    # MQT-Predictor (RL) agent. Absent RL results, the figures degrade to
    # Qiskit O0-O3 + ML-ranker (no Oracle, no ML-regressor).
    rl_available = rl_results is not None and rl_results.exists()
    if rl_available:
        logger.info("Building RL comparison from %s ...", rl_results)
        rl_results_df = rl_comparison.load_rl_results(rl_results)
        rl_comparison_df = rl_comparison.build_rl_comparison(comparison, rl_results_df)
        figure_frame = rl_comparison_df
    else:
        logger.info("Skipping RL comparison (no --rl-results provided or file missing).")
        rl_comparison_df = None
        figure_frame = comparison

    # Figures show the reduced, RL-aware method set (Oracle and ML-regressor dropped).
    figure_columns = optimization_report.figure_method_columns(pipelines, include_rl=rl_available)
    figure_category_aggregates_df = optimization_report.aggregate_by_category(figure_frame, figure_columns)
    optimization_report.plot_gatecount_distribution(
        figure_frame, figure_columns, figures / "gatecount_distribution.png",
    )
    # Two variants: the full set of categories, and a zoomed-in version that
    # drops categories where no method achieves any reduction.
    optimization_report.plot_per_category_reduction(
        figure_category_aggregates_df, figure_columns, figures / "per_category_reduction.png",
    )
    optimization_report.plot_per_category_reduction(
        figure_category_aggregates_df, figure_columns, figures / "per_category_reduction_nonzero.png",
        min_display_reduction=0,
    )

    compile_time_figure_df = compile_time_df[~compile_time_df["method"].isin(["oracle", "ml_regressor"])].copy()
    if rl_available and "rl_elapsed_sec" in figure_frame.columns:
        rl_compile_times = figure_frame["rl_elapsed_sec"].dropna()
        if len(rl_compile_times):
            rl_compile_row = pd.DataFrame([{
                "method": "rl",
                "mean_compile_sec": float(rl_compile_times.mean()),
                "median_compile_sec": float(rl_compile_times.median()),
                "n_circuits": int(len(rl_compile_times)),
            }])
            compile_time_figure_df = pd.concat([compile_time_figure_df, rl_compile_row], ignore_index=True)
    optimization_report.plot_compile_time_by_method(
        compile_time_figure_df, figures / "compile_time_by_method.png",
    )

    subgroup_metrics_df = subgroups.compute_subgroup_metrics(pipelines)
    subgroups.write_subgroup_report(subgroup_metrics_df, tables, figures)

    # Remaining RL-specific artefacts (per-circuit table, head-to-head, scatter).
    rl_artefacts: dict[str, Path] = {}
    if rl_available:
        our_method_columns = [
            column for column in ("ml_cx_regressor", "ml_cx_ranker", "oracle_cx")
            if column in comparison.columns
        ]
        rl_artefacts = rl_comparison.write_rl_comparison_report(
            rl_comparison_df, our_method_columns, tables, figures,
        )

    if not skip_shap:
        from ml.shap_analysis import shap_on_pipeline
        for label, pipeline in pipelines.items():
            logger.info("Running SHAP for %s ...", label)
            shap_on_pipeline(
                pipeline, figures / "shap" / label,
                top_k=shap_top_k,
                max_interaction_samples=shap_interaction_samples,
                class_fn=algorithm_class,
            )
    else:
        logger.info("Skipping SHAP (--skip-shap).")

    artefacts = {
        "accuracy_summary": tables / "accuracy_summary.csv",
        "per_circuit_gatecount": tables / "per_circuit_gatecount.csv",
        "optimization_by_category": tables / "optimization_by_category.csv",
        "headtohead_vs_qiskit": tables / "headtohead_vs_qiskit.csv",
        "subgroup_metrics": tables / "subgroup_metrics.csv",
        "compile_time_by_method": tables / "compile_time_by_method.csv",
        "qiskit_baselines": baselines_path,
        "gatecount_distribution": figures / "gatecount_distribution.png",
        "per_category_reduction": figures / "per_category_reduction.png",
        "per_category_reduction_nonzero": figures / "per_category_reduction_nonzero.png",
        "compile_time_by_method_figure": figures / "compile_time_by_method.png",
        "subgroup_rd": figures / "subgroup_rd.png",
    }
    if test_size > 0:
        artefacts["test_circuits"] = tables / "test_circuits.csv"
    artefacts.update(rl_artefacts)
    return artefacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Generated dataset CSV.")
    parser.add_argument("--qasm-dir", type=Path, required=True,
                        help="Directory of MQT-Bench *.qasm files.")
    parser.add_argument("--outdir", type=Path, default=Path("results"),
                        help="Root output directory (default: results/).")
    parser.add_argument("--models", nargs="+", default=["regressor", "ranker"],
                        choices=["regressor", "ranker"],
                        help="Which pipelines to tune + include in the report.")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Group-aware test holdout fraction (default 0.2). "
                             "Set to 0 to disable.")
    parser.add_argument("--baselines-path", type=Path, default=None,
                        help="Existing Qiskit baselines CSV. Must be pre-computed.")
    parser.add_argument("--rl-results", type=Path, default=None,
                        help="Per-circuit RL results CSV (MQT-Predictor) to compare "
                             "against on the test set; skipped if absent.")
    parser.add_argument("--skip-shap", action="store_true",
                        help="Skip the SHAP step (slow; compute once the rest is stable).")
    parser.add_argument("--shap-top-k", type=int, default=10)
    parser.add_argument("--shap-interaction-samples", type=int, default=500)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("qiskit").setLevel(logging.WARNING)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    run_evaluation(
        args.input, args.qasm_dir, args.outdir,
        models=tuple(args.models),
        n_trials=args.n_trials,
        n_splits=args.n_splits,
        seed=args.seed,
        test_size=args.test_size,
        baselines_path=args.baselines_path,
        rl_results=args.rl_results,
        skip_shap=args.skip_shap,
        shap_top_k=args.shap_top_k,
        shap_interaction_samples=args.shap_interaction_samples,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())