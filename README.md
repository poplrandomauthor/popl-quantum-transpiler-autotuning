# Learning Qiskit Transpiler Optimization Passes

Research code on learning **which Qiskit transpiler optimization passes to enable for a given quantum circuit** so that the resulting circuit uses as few two-qubit (CX) gates as possible.

The pipeline samples pass configurations from a feature model, runs each configuration on a corpus of circuits, builds a labeled dataset, and trains XGBoost models to predict the best configuration for unseen circuits.

Methodologically this is a **learned init stage**: optimization runs hardware-agnostically, meaning no target, basis, or coupling map (all-to-all connectivity assumed), exactly like Qiskit's own transpiler *init stage*, and a fixed translation to the basis `B = {Rz, SX, X, CX}` is applied afterward to measure the two-qubit gate count.

## Quick start

Everything runs inside Docker. The `Makefile` is the canonical entry point.

```bash
make build       # build the Docker image once
make dataset     # 1. sample configurations and generate the dataset
make baselines   # 2. compute Qiskit O0..O3 reference numbers
make evaluate    # 3. train models and produce all tables/figures
make verify      # 4. (optional) check optimized circuits are equivalent to the originals
```

Each step writes its output under `results/<RUN_ID>/...`. The shell scripts behind these targets mint a fresh `RUN_ID` automatically. To adapt experiment-specific settings — including switching between a fast smoke run and a full run via `RUN_MODE`, and the sharding/parallelism, seeds, timeouts, and paths — edit the corresponding script in `scripts/` that the relevant `make` target invokes (`generate-dataset.sh`, `compute-baselines.sh`, `run-evaluation.sh`, `verify-equivalence.sh`).

The exact artifacts the publication reports on are contained in [`results/20260630-162414-dc84d5/`](results/20260630-162414-dc84d5). Note that our experiment also persists the optimized QASM circuits (under `results/<RUN_ID>/optimized_qasm/`), but due to the size of these files they are **not** included in this repository — if you need them, please contact us.

For ad-hoc development without Docker, install `requirements.txt` and put `src/` on `PYTHONPATH`; the modules under `src/data_pipeline/` and `src/evaluation/` can then be invoked directly (see the shell scripts in `scripts/` for example commands).

## What the pipeline does

1. **Sample configurations.** A feature model describes which optimization passes exist and how they may be combined. A t-wise sampler (YASA) produces a set of valid pass configurations.
2. **Generate the dataset.** For every (circuit, configuration) pair: measure the baseline two-qubit gate count, run the custom (hardware-agnostic) pass manager followed by a fixed translation to basis `B`, and record circuit features, the resulting CX count, and the compile time.
3. **Train models.** An XGBoost regressor predicts the optimization ratio (baseline / optimized) and an XGBoost ranker orders configurations per circuit. Hyperparameters are tuned with Optuna; circuits never straddle the train/validation split.
4. **Evaluate.** Compare the model's chosen configuration against Qiskit's hardware-agnostic **init stage** at O0..O3 (run the same way — no target/basis/coupling, then translated to `B`) and against the oracle, broken down per circuit and per algorithm class. Compile times and SHAP feature importance are reported too.
5. **Verify (optional).** Use `mqt.qcec` to check that the optimized circuits are functionally equivalent to the inputs.

## Beyond the publication

The results reported in the publication are only part of the overall evaluation we carried out. The concrete run behind the publication lives in [`results/20260630-162414-dc84d5/`](results/20260630-162414-dc84d5) (in the artifact paths below, read `results/<RUN_ID>/` as that directory). Several artifacts and experiments are included in this codebase but were condensed or omitted from the publication for space; they can all be reproduced by running the pipeline.

- **Direct optimization-ratio regressor.** In addition to the learning-to-rank predictor, we also trained a machine learning predictor that directly regresses the optimization ratio for a circuit–configuration pair; the regressed scores can then be sorted to induce an ordering over configurations in the same way as the ranker. Because this variant achieved slightly worse results, we omitted it from the publication. Both models are part of this codebase (see `src/ml/ml_pipeline.py`).
- **Full explanatory-variable listing and dataset.** The paper describes the 62-dimensional explanatory-variable vector at a high level; the complete definition of every variable lives in `src/data_pipeline/explanatory_variables_calculator.py`, and the full labeled dataset (one row per circuit–configuration pair) is produced under `results/<RUN_ID>/dataset/`.
- **Per-class SHAP explanations.** The paper shows SHAP mean/beeswarm plots for one circuit class. The evaluation actually generates mean-|SHAP| and beeswarm plots for all circuit classes. The full set is written under `results/<RUN_ID>/evaluation/figures/shap/`.
- **Equivalence verification.** To confirm that the reported reductions preserve circuit semantics, optimized circuits can be checked for functional equivalence against their inputs with `mqt.qcec` (`src/verification/`).
- **Tuned models.** The Optuna-tuned hyperparameters and trained models are under `results/<RUN_ID>/evaluation/`.

### Simplifications in the machine-learning section

For readability, the paper's machine-learning section (§4.5) abstracts away a few implementation details that are fully specified in `src/ml/ml_pipeline.py`:

- **The NDCG gains are discretized, and the number of levels is tuned.** §4.5 describes NDCG as comparing the predicted ordering against gains induced by the Optimization Ratio. NDCG requires discrete relevance labels, so the continuous optimization ratio is not used directly as the gain: per circuit it is binned into integer relevance levels via dense rank-based binning (`_relevance_from_ratio`). The number of buckets (`n_rel_levels`) is not a fixed constant but a hyperparameter tuned by Optuna over the range 3–20.
- **The tuning objective and search space are concrete.** §5.1 says Optuna searches for hyperparameters that maximize model performance. Specifically, the ranker is tuned to minimize the mean Rank Difference (the true rank of the predicted top-1 configuration) under 5-fold `GroupKFold`, over the search space in `_suggest_xgb_params` (`max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`) plus `n_rel_levels`. Trees are grown up to 1500 estimators with early stopping (50 rounds), and the final estimator count is the fold-averaged best iteration.

## Repository layout

```
src/
  transpiler/        Construction of legal Qiskit PassManagers from a config
  data_pipeline/     Sampling, configuration loading, dataset generation
  ml/                XGBoost regressor and ranker, plus SHAP analysis
  evaluation/        Qiskit baselines and final reports/figures
  verification/      Equivalence checking with mqt.qcec

scripts/             Shell entry points wrapped by the Makefile
tools/               YASA sampler jar

data/                INPUTS (read-only at runtime)
  raw/               Full MQT-Bench QASM circuit corpus
  smoke_diverse/     Small subset for fast iteration
  feature_model/     UVL feature model of the optimization passes

results/<RUN_ID>/    OUTPUTS — everything produced by one experiment
  configurations/    Compiled pass configurations and the FeatureIDE XML
  dataset/           Per-(circuit, config) rows used for training
  baselines/         Qiskit O0..O3 reference gate counts
  optimized_qasm/    Optimized circuits (when persisted; excluded from the repo — contact us)
  verification/      Equivalence-check results
  evaluation/        Final tables, figures, and trained model parameters
```

## Requirements

- Docker (recommended), or Python 3 with `requirements.txt` installed and `src/` on `PYTHONPATH`.
- Java runtime, used by the YASA sampler in `tools/yasa-sampler.jar`.

## Acknowledgement
This code was partially written with assistance of generative AI tools such as Google Gemini. 

