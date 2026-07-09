"""Machine learning pipelines for predicting optimal Qiskit compiler configurations.

This module provides two approaches for predicting the best pass manager configuration:
a point-wise regressor (predicting optimization ratios directly) and a pair-wise ranker
(ranking configurations per circuit using NDCG). Both pipelines use Optuna for
hyperparameter tuning and employ GroupKFold cross-validation to strictly prevent
data leakage across train and validation splits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Callable, Iterable, Sequence

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

ID_COLS = ("circuit_id", "config_id")
TARGET_COL = "optimization_ratio"
META_COLS = (
    "raw_config_json",
    "baseline_2q_gate_count",
    "optimized_2q_gate_count",
    "optimization_ratio",
    "status",
    "error_msg",
    "elapsed_sec",
    "optimize_sec",
    "translate_sec",
)


def _pass_map_keys() -> list[str]:
    """Retrieves the list of concrete pass names recognized by the builder."""
    from transpiler.pass_manager_builder import CustomPassManagerBuilder

    return sorted(CustomPassManagerBuilder.PASS_MAP.keys())


@dataclass
class DatasetSplit:
    df: pd.DataFrame
    feature_cols: list[str]
    config_cols: list[str]
    groups: np.ndarray  # Groups rows by circuit to prevent data leakage across splits.

    @property
    def X(self) -> pd.DataFrame:
        return self.df[self.feature_cols + self.config_cols].astype(float)

    @property
    def y(self) -> np.ndarray:
        return self.df[TARGET_COL].to_numpy(dtype=float)


def _subsplit(split: "DatasetSplit", row_mask: np.ndarray) -> "DatasetSplit":
    df = split.df[row_mask].reset_index(drop=True)
    return DatasetSplit(
        df=df,
        feature_cols=list(split.feature_cols),
        config_cols=list(split.config_cols),
        groups=df["circuit_id"].to_numpy(),
    )


def train_test_split_by_groups(
    split: "DatasetSplit",
    *,
    test_size: float = 0.2,
    seed: int = 42,
    stratify: np.ndarray | None = None,
) -> tuple["DatasetSplit", "DatasetSplit"]:
    """Creates a disjoint, group-aware train/test split.

    Ensures that all rows for a given circuit remain entirely within either the
    training or the testing set to prevent data leakage. If a stratification array
    is provided, it samples test circuits proportionally across algorithm categories.

    Args:
        split: The complete dataset split to divide.
        test_size: The fraction of groups (circuits) to hold out for testing.
        seed: Random seed for reproducibility.
        stratify: Optional 1-D array of category labels aligned with unique circuits.

    Returns:
        A tuple containing the train DatasetSplit and the test DatasetSplit.
    """
    if not 0.0 <= test_size < 1.0:
        raise ValueError(f"test_size must be in [0, 1); got {test_size}")
    rng = np.random.default_rng(seed)
    unique_circuits = pd.unique(split.groups)
    n_total = len(unique_circuits)

    if test_size == 0.0 or n_total == 0:
        empty = _subsplit(split, np.zeros(len(split.df), dtype=bool))
        return split, empty

    if stratify is None:
        n_test = max(1, int(round(test_size * n_total)))
        n_test = min(n_test, n_total - 1)  # always leave >=1 train circuit
        test_circuits = set(unique_circuits[rng.permutation(n_total)[:n_test]])
    else:
        if len(stratify) != n_total:
            raise ValueError(
                f"stratify length {len(stratify)} != n unique groups {n_total}"
            )
        test_circuits: set = set()
        for strat_category_label in pd.unique(stratify):
            strat_circuit_mask = stratify == strat_category_label
            cat_circuits = unique_circuits[strat_circuit_mask]
            n_cat = len(cat_circuits)
            if n_cat <= 1:
                continue  # singleton category stays in train
            n_cat_test = max(1, int(round(test_size * n_cat)))
            n_cat_test = min(n_cat_test, n_cat - 1)
            test_circuits.update(cat_circuits[rng.permutation(n_cat)[:n_cat_test]])

    test_mask = np.isin(split.groups, np.array(list(test_circuits), dtype=object))
    train_mask = ~test_mask
    return _subsplit(split, train_mask), _subsplit(split, test_mask)


def load_dataset(
    path: str | Iterable[str],
    drop_trivial: bool = True,
    keep_status: Sequence[str] = ("ok",),
) -> DatasetSplit:
    """Loads and sanitizes generated CSV shards into a DatasetSplit.

    Filters out invalid configurations, extracts features, and enforces strict
    row ordering so that circuits are grouped contiguously (a hard requirement
    for the XGBRanker).

    Args:
        path: A single path or iterable of paths to the CSV shards.
        drop_trivial: Whether to drop circuits flagged as having trivial baselines.
        keep_status: Sequence of status flags to retain - we use ok only

    Returns:
        A sanitized DatasetSplit object.
    """
    paths = [path] if isinstance(path, str) else list(path)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    df = df[df["status"].isin(keep_status)].copy()
    if drop_trivial and "trivial_baseline" not in keep_status:
        df = df[df["status"] != "trivial_baseline"]
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    pass_names = set(_pass_map_keys())
    config_cols = [c for c in df.columns if c in pass_names]
    df[config_cols] = df[config_cols].astype(int)

    excluded = set(ID_COLS) | set(META_COLS) | set(config_cols)
    feature_cols = [c for c in df.columns if c not in excluded]

    # Sort so each circuit's rows are contiguous — required by XGBRanker.
    df = df.sort_values(list(ID_COLS)).reset_index(drop=True)

    groups = df["circuit_id"].to_numpy()
    return DatasetSplit(df=df, feature_cols=feature_cols, config_cols=config_cols, groups=groups)


def rmse(true_target_ratios: np.ndarray, predicted_target_scores: np.ndarray) -> float:
    """Calculates the root mean squared error between true and predicted ratios."""
    return float(np.sqrt(np.mean((true_target_ratios - predicted_target_scores) ** 2)))


def _cached_cv_predictions(
    pipeline,
    compute_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retrieves cached cross-validation predictions to prevent redundant computation."""
    if not pipeline.best_params:
        raise RuntimeError("Call .tune() first.")
    cache = pipeline._cv_cache
    if cache is not None and cache[0] == pipeline.best_params:
        return cache[1]
    result = compute_fn()
    pipeline._cv_cache = (dict(pipeline.best_params), result)
    return result


def _ranks(values: np.ndarray) -> np.ndarray:
    """Calculates dense descending ranks for an array of values.

    Scipy's rankdata natively assigns rank 1 to the smallest value. By passing
    negative values, rank 1 maps to the largest value. We subtract 1 to ensure
    the absolute best rank starts at 0.
    """
    return rankdata(-values, method='dense') - 1


def per_group_rank_metrics(
        true_target_ratios: np.ndarray,
        predicted_target_scores: np.ndarray,
        groups: np.ndarray,
        num_passes: np.ndarray,
        config_ids: np.ndarray,
        top_k: Sequence[int] = (1, 3),
) -> dict[str, float]:
    """Calculates ranking quality metrics across multiple circuit groups.

        Args:
            true_target_ratios: Ground truth optimization ratios.
            predicted_target_scores: Model predictions.
            groups: Array identifying the circuit group for each row.
            num_passes: Number of passes in each configuration (used for tie-breaking).
            config_ids: Configuration identifiers (used for tie-breaking).
            top_k: Thresholds for calculating top-k accuracy.

        Returns:
            A dictionary containing aggregated rank difference, regret, and accuracy metrics.
    """
    aggregated_metrics_dict: dict[str, list[float]] = {"rd": [], "rank_abs_diff": [], "regret": []}
    top_k_accuracy_counters: dict[int, list[int]] = {k: [] for k in top_k}

    for current_circuit_group_id in pd.unique(groups):
        current_group_boolean_mask = groups == current_circuit_group_id
        group_true_ratios = np.asarray(true_target_ratios)[current_group_boolean_mask]
        group_predicted_scores = np.asarray(predicted_target_scores)[current_group_boolean_mask]
        group_pass_counts = np.asarray(num_passes)[current_group_boolean_mask]
        group_config_ids = np.asarray(config_ids)[current_group_boolean_mask]

        if len(group_true_ratios) < 2:
            continue

        group_true_dense_ranking = _ranks(group_true_ratios)   # dense, descending; best -> 0

        tie_broken_prediction_sort_indexes = np.lexsort((group_config_ids, group_pass_counts, -group_predicted_scores))

        # RD: True rank of the single deterministic top-1 pick
        top_1_true_rank = group_true_dense_ranking[tie_broken_prediction_sort_indexes[0]]
        aggregated_metrics_dict["rd"].append(float(top_1_true_rank))

        # Calculate the absolute difference between true ranks and predicted ranks across all pairs.
        group_predicted_ranks = np.zeros_like(group_predicted_scores, dtype=int)
        group_predicted_ranks[tie_broken_prediction_sort_indexes] = np.arange(len(group_predicted_scores))
        aggregated_metrics_dict["rank_abs_diff"].append(float(np.mean(np.abs(group_true_dense_ranking - group_predicted_ranks))))

        # Regret is the absolute performance gap between the optimal ratio and our top-1 pick's ratio.
        best_true_ratio = float(np.max(group_true_ratios))
        achieved_ratio = float(group_true_ratios[tie_broken_prediction_sort_indexes[0]])
        aggregated_metrics_dict["regret"].append(best_true_ratio - achieved_ratio)

        # Top-k accuracy: Does the true best ratio appear anywhere within our top-k predictions?
        true_ratios_sorted_by_predictions = group_true_ratios[tie_broken_prediction_sort_indexes]
        for k in top_k:
            hit = bool(np.any(true_ratios_sorted_by_predictions[:k] == best_true_ratio))
            top_k_accuracy_counters[k].append(int(hit))

    final_metrics_summary: dict[str, float] = {
        "rd_mean": float(np.mean(aggregated_metrics_dict["rd"])) if aggregated_metrics_dict["rd"] else float("nan"),
        "avg_rank_diff": float(np.mean(aggregated_metrics_dict["rank_abs_diff"])) if aggregated_metrics_dict["rank_abs_diff"] else float("nan"),
        "regret_mean": float(np.mean(aggregated_metrics_dict["regret"])) if aggregated_metrics_dict["regret"] else float("nan"),
        "regret_median": float(np.median(aggregated_metrics_dict["regret"])) if aggregated_metrics_dict["regret"] else float("nan"),
    }
    for k, hits in top_k_accuracy_counters.items():
        final_metrics_summary[f"top_{k}_acc"] = float(np.mean(hits)) if hits else float("nan")

    return final_metrics_summary


DEFAULT_REGRESSOR_PARAMS: dict = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "n_estimators": 1500,
    "n_jobs": 4,
    "early_stopping_rounds": 50,
    "verbosity": 0,
}


def _suggest_xgb_params(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-2, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
    }


def _finalize_best_params(defaults: dict, study: optuna.Study, seed: int) -> dict:
    # Lock in the averaged optimal iteration count found during tuning.
    # We strip out 'early_stopping_rounds' so subsequent fit/predict calls do not demand an eval_set.
    params = {**defaults, **study.best_params, "random_state": seed}
    best_iter = study.best_trial.user_attrs.get("best_iteration_mean")
    if best_iter is not None:
        params["n_estimators"] = max(1, int(best_iter))
    params.pop("early_stopping_rounds", None)
    return params


@dataclass
class RegressionPipeline:
    split: DatasetSplit
    n_splits: int = 5
    seed: int = 42
    test_split: DatasetSplit | None = None
    study: optuna.Study | None = None
    best_params: dict = field(default_factory=dict)
    model: xgb.XGBRegressor | None = None
    _cv_cache: tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = field(
        default=None, init=False, repr=False,
    )

    @property
    def eval_split(self) -> DatasetSplit:
        """Returns the held-out test split if set; otherwise falls back to the training split."""
        return self.test_split if self.test_split is not None else self.split

    def _cv(self) -> GroupKFold:
        n_groups = len(np.unique(self.split.groups))
        return GroupKFold(n_splits=min(self.n_splits, n_groups))

    def _objective(self, trial: optuna.Trial) -> float:
        params = {**DEFAULT_REGRESSOR_PARAMS, **_suggest_xgb_params(trial), "random_state": self.seed}
        explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers = self.split.X.to_numpy(), self.split.y, self.split.groups
        scores: list[float] = []
        best_iters: list[int] = []
        for training_fold_indexes, validation_fold_indexes in self._cv().split(explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers):
            model = xgb.XGBRegressor(**params)
            model.fit(explanatory_variables_matrix[training_fold_indexes], target_optimization_ratios[training_fold_indexes], eval_set=[(explanatory_variables_matrix[validation_fold_indexes], target_optimization_ratios[validation_fold_indexes])], verbose=False)
            best_iters.append(int(model.best_iteration) + 1)
            scores.append(rmse(target_optimization_ratios[validation_fold_indexes], model.predict(explanatory_variables_matrix[validation_fold_indexes])))
        trial.set_user_attr("best_iteration_mean", int(round(float(np.mean(best_iters)))))
        return float(np.mean(scores))

    def tune(self, n_trials: int = 30, timeout: float | None = None) -> optuna.Study:
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        self.study = optuna.create_study(direction="minimize", sampler=sampler)
        self.study.optimize(self._objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False, n_jobs=8)
        self.best_params = _finalize_best_params(DEFAULT_REGRESSOR_PARAMS, self.study, self.seed)
        return self.study

    def fit_best(self) -> xgb.XGBRegressor:
        if not self.best_params:
            raise RuntimeError("Call .tune() first.")
        self.model = xgb.XGBRegressor(**self.best_params)
        self.model.fit(self.split.X.to_numpy(), self.split.y)
        return self.model

    def cv_predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generates out-of-fold predictions on the training data using tuned parameters.

        Note: If the best parameters were tuned over this exact GroupKFold partition,
        these predictions suffer from selection bias. Thus, besides smoke-tests, we use a test_size value > 0.
        """
        def _compute() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers = self.split.X.to_numpy(), self.split.y, self.split.groups
            out_of_fold_prediction_array = np.full_like(target_optimization_ratios, np.nan, dtype=float)
            for training_fold_indexes, validation_fold_indexes in self._cv().split(explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers):
                model = xgb.XGBRegressor(**self.best_params)
                model.fit(explanatory_variables_matrix[training_fold_indexes], target_optimization_ratios[training_fold_indexes])
                out_of_fold_prediction_array[validation_fold_indexes] = model.predict(explanatory_variables_matrix[validation_fold_indexes])
            return target_optimization_ratios, out_of_fold_prediction_array, circuit_group_identifiers
        return _cached_cv_predictions(self, _compute)

    def eval_predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generates unbiased predictions on the held-out test split."""
        if self.test_split is None:
            raise RuntimeError("No test_split set; cannot run held-out evaluation.")
        if self.model is None:
            raise RuntimeError("Call .fit_best() first.")
        explanatory_variables_matrix = self.test_split.X.to_numpy()
        return self.test_split.y, self.model.predict(explanatory_variables_matrix), self.test_split.groups

    def predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns honest test predictions if available, falling back to out-of-fold predictions."""
        if self.test_split is not None:
            return self.eval_predictions()
        return self.cv_predictions()

    def save(self, outdir: Path, label: str) -> None:
        """Persists the tuned hyperparameters and fitted model to disk."""
        outdir.mkdir(parents=True, exist_ok=True)
        if self.best_params:
            params_path = outdir / f"best_params_{label}.json"
            params_path.write_text(json.dumps(self.best_params, indent=2, default=str))

        if self.model is not None:
            model_path = outdir / f"{label}_model.json"
            self.model.save_model(model_path)


def _relevance_from_ratio(
    target_optimization_ratios: np.ndarray,
    circuit_group_identifiers: np.ndarray,
    n_relevance_levels: int = 5,
) -> np.ndarray:
    """Bucketizes continuous optimization ratios into discrete integer relevance labels.

    NDCG ranking requires discrete relevance scores. This uses dense rank-based
    binning so that configurations with identical optimization ratios receive
    the exact same label. This invariance ensures the metric cannot be skewed
    by having multiple configurations tied at the same performance level.
    """
    relevance_label_array = np.zeros_like(target_optimization_ratios, dtype=int)
    for current_circuit_group_id in pd.unique(circuit_group_identifiers):
        current_group_boolean_mask = circuit_group_identifiers == current_circuit_group_id
        group_optimization_ratios = target_optimization_ratios[current_group_boolean_mask]

        # Handle edge cases where ranking is impossible by assigning maximum relevance to all.
        if len(group_optimization_ratios) <= 1 or len(np.unique(group_optimization_ratios)) == 1:
            relevance_label_array[current_group_boolean_mask] = n_relevance_levels - 1
            continue

        ascending_dense_ranks = rankdata(group_optimization_ratios, method='dense')

        # Shift to 0-based indexing
        zero_index_ranks = ascending_dense_ranks - 1

        # Normalize between 0.0 and 1.0 using the maximum rank in this group
        max_rank = np.max(zero_index_ranks)

        # Scale to our desired number of integer buckets (0 to n_relevance_levels - 1)
        buckets_relevance_scores = np.floor((zero_index_ranks / max_rank) * (n_relevance_levels - 1)).astype(int)

        relevance_label_array[current_group_boolean_mask] = buckets_relevance_scores

    return relevance_label_array


DEFAULT_RANKER_PARAMS: dict = {
    "objective": "rank:ndcg",
    "eval_metric": "ndcg",
    "tree_method": "hist",
    "n_estimators": 1500,
    "n_jobs": 4,
    "early_stopping_rounds": 50,
    "verbosity": 0,
}


@dataclass
class RankerPipeline:
    split: DatasetSplit
    n_splits: int = 5
    seed: int = 42
    n_rel_levels: int = 5
    test_split: DatasetSplit | None = None
    study: optuna.Study | None = None
    best_params: dict = field(default_factory=dict)
    model: xgb.XGBRanker | None = None
    _cv_cache: tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = field(
        default=None, init=False, repr=False,
    )

    @property
    def eval_split(self) -> DatasetSplit:
        return self.test_split if self.test_split is not None else self.split

    def _cv(self) -> GroupKFold:
        n_groups = len(np.unique(self.split.groups))
        return GroupKFold(n_splits=min(self.n_splits, n_groups))

    def _fit_fold(
        self,
        params: dict,
        training_explanatory_variables_matrix,
        training_relevance_labels,
        training_query_group_ids,
        *,
        validation_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> xgb.XGBRanker:
        # XGBRanker requires training data to be sorted strictly by group IDs (qid)
        # to correctly establish fold boundaries during fitting.
        training_group_sort_indexes = np.argsort(training_query_group_ids, kind="stable")
        training_explanatory_variables_matrix, training_relevance_labels, training_query_group_ids = training_explanatory_variables_matrix[training_group_sort_indexes], training_relevance_labels[training_group_sort_indexes], training_query_group_ids[training_group_sort_indexes]
        _, training_group_sizes = np.unique(training_query_group_ids, return_counts=True)
        model = xgb.XGBRanker(**params)
        if validation_data is not None:
            validation_explanatory_variables_matrix, validation_relevance_labels, validation_query_group_ids = validation_data
            validation_group_sort_indexes = np.argsort(validation_query_group_ids, kind="stable")
            validation_explanatory_variables_matrix, validation_relevance_labels, validation_query_group_ids = validation_explanatory_variables_matrix[validation_group_sort_indexes], validation_relevance_labels[validation_group_sort_indexes], validation_query_group_ids[validation_group_sort_indexes]
            _, validation_group_sizes = np.unique(validation_query_group_ids, return_counts=True)
            model.fit(
                training_explanatory_variables_matrix, training_relevance_labels, group=training_group_sizes,
                eval_set=[(validation_explanatory_variables_matrix, validation_relevance_labels)], eval_group=[validation_group_sizes],
                verbose=False,
            )
        else:
            model.fit(training_explanatory_variables_matrix, training_relevance_labels, group=training_group_sizes)
        return model

    def _objective(self, trial: optuna.Trial) -> float:
        params = {**DEFAULT_RANKER_PARAMS, **_suggest_xgb_params(trial), "random_state": self.seed}
        n_relevance_levels = trial.suggest_int("n_rel_levels", 3, 20)
        explanatory_variables_matrix = self.split.X.to_numpy()
        target_optimization_ratios = self.split.y
        circuit_group_identifiers = self.split.groups
        ndcg_relevance_labels = _relevance_from_ratio(target_optimization_ratios, circuit_group_identifiers, n_relevance_levels)

        train_split_df = self.split.df
        num_passes = train_split_df[self.split.config_cols].sum(axis=1).to_numpy()
        config_ids = train_split_df["config_id"].to_numpy()

        rank_difference_scores: list[float] = []
        best_iters: list[int] = []
        for training_fold_indexes, validation_fold_indexes in self._cv().split(explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers):
            model = self._fit_fold(
                params, explanatory_variables_matrix[training_fold_indexes], ndcg_relevance_labels[training_fold_indexes], circuit_group_identifiers[training_fold_indexes],
                validation_data=(explanatory_variables_matrix[validation_fold_indexes], ndcg_relevance_labels[validation_fold_indexes], circuit_group_identifiers[validation_fold_indexes]),
            )
            best_iters.append(int(model.best_iteration) + 1)
            validation_fold_predictions = model.predict(explanatory_variables_matrix[validation_fold_indexes])
            metrics = per_group_rank_metrics(target_optimization_ratios[validation_fold_indexes], validation_fold_predictions, circuit_group_identifiers[validation_fold_indexes], num_passes[validation_fold_indexes], config_ids[validation_fold_indexes])
            rank_difference_scores.append(metrics["rd_mean"])

        trial.set_user_attr("best_iteration_mean", int(round(float(np.mean(best_iters)))))
        return float(np.mean(rank_difference_scores))

    def tune(self, n_trials: int = 30, timeout: float | None = None) -> optuna.Study:
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        self.study = optuna.create_study(direction="minimize", sampler=sampler)
        self.study.optimize(self._objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False, n_jobs=8)
        self.best_params = _finalize_best_params(DEFAULT_RANKER_PARAMS, self.study, self.seed)

        self.n_rel_levels = self.best_params.get("n_rel_levels", 5)
        return self.study

    def fit_best(self) -> xgb.XGBRanker:
        if not self.best_params:
            raise RuntimeError("Call .tune() first.")
        ndcg_relevance_labels = _relevance_from_ratio(self.split.y, self.split.groups, self.n_rel_levels)
        xgb_params = {k: v for k, v in self.best_params.items() if k != "n_rel_levels"}
        self.model = self._fit_fold(xgb_params, self.split.X.to_numpy(), ndcg_relevance_labels, self.split.groups)
        return self.model

    def cv_predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def _compute() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers = self.split.X.to_numpy(), self.split.y, self.split.groups
            ndcg_relevance_labels = _relevance_from_ratio(target_optimization_ratios, circuit_group_identifiers, self.n_rel_levels)
            out_of_fold_prediction_array = np.full_like(target_optimization_ratios, np.nan, dtype=float)

            xgb_params = {k: v for k, v in self.best_params.items() if k != "n_rel_levels"}
            for training_fold_indexes, validation_fold_indexes in self._cv().split(explanatory_variables_matrix, target_optimization_ratios, circuit_group_identifiers):
                model = self._fit_fold(xgb_params, explanatory_variables_matrix[training_fold_indexes], ndcg_relevance_labels[training_fold_indexes], circuit_group_identifiers[training_fold_indexes])
                out_of_fold_prediction_array[validation_fold_indexes] = model.predict(explanatory_variables_matrix[validation_fold_indexes])
            return target_optimization_ratios, out_of_fold_prediction_array, circuit_group_identifiers
        return _cached_cv_predictions(self, _compute)

    def eval_predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.test_split is None:
            raise RuntimeError("No test_split set; cannot run held-out evaluation.")
        if self.model is None:
            raise RuntimeError("Call .fit_best() first.")
        explanatory_variables_matrix = self.test_split.X.to_numpy()
        return self.test_split.y, self.model.predict(explanatory_variables_matrix), self.test_split.groups

    def predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.test_split is not None:
            return self.eval_predictions()
        return self.cv_predictions()

    def save(self, outdir: Path, label: str) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        if self.best_params:
            params_path = outdir / f"best_params_{label}.json"
            params_path.write_text(json.dumps(self.best_params, indent=2, default=str))

        if self.model is not None:
            model_path = outdir / f"{label}_model.json"
            self.model.save_model(model_path)


def evaluate_cv(pipeline: RegressionPipeline | RankerPipeline) -> dict[str, float]:
    """Evaluates a fitted pipeline and returns a dictionary of performance metrics.

        Extracts predictions and computes rank-based metrics. Calculates RMSE only
        for the regressor; RMSE is invalid for the ranker because it outputs relative scores.
    """
    true_target_ratios, predicted_target_scores, circuit_group_identifiers = pipeline.predictions()

    evaluation_split_df = pipeline.eval_split.df
    num_passes = evaluation_split_df[pipeline.eval_split.config_cols].sum(axis=1).to_numpy()
    config_ids = evaluation_split_df["config_id"].to_numpy()

    metrics = per_group_rank_metrics(true_target_ratios, predicted_target_scores, circuit_group_identifiers, num_passes, config_ids)

    if isinstance(pipeline, RegressionPipeline):
        metrics["rmse"] = rmse(true_target_ratios, predicted_target_scores)
    else:
        metrics["rmse"] = float("nan")

    return metrics
