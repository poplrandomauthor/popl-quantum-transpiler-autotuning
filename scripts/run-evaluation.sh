#!/bin/bash
# run-evaluation.sh - evaluation (ML tuning + reports + SHAP) in Docker.
#
# Consumes:
#   results/<RUN_ID>/dataset/explanatory_variables.csv   - (required)
#   data/raw/                                            - MQT-Bench QASMs (required)
#   results/<RUN_ID>/baselines/qiskit_baselines.csv      - Qiskit O0..O3 (required)
#
# Optional input:
#   data/mqt_predictor_data/rl_per_circuit_gatecount.csv - external RL results
#
# Produces (under results/<RUN_ID>/evaluation/):
#   tables/accuracy_summary.csv                - metrics per model
#   tables/per_circuit_gatecount.csv           - per-circuit join
#   tables/optimization_by_category.csv        - per-MQT-category
#   tables/subgroup_metrics.csv                - per-algorithm metrics
#   tables/mqt_predictor_comparison.csv        - per-circuit RL-vs-ours (if RL input)
#   tables/headtohead_vs_rl.csv                - RL win/draw/loss summary (if RL input)
#   figures/gatecount_distribution.png         - distribution plot
#   figures/per_category_reduction.png         - per-category bar chart
#   figures/subgroup_rd.png                    - per-algorithm RD
#   figures/rl_per_category_reduction.png      - RL-vs-ours per category (if RL input)
#   figures/rl_gatecount_distribution.png      - RL-vs-ours distribution (if RL input)
#   figures/rl_vs_ours_scatter.png             - RL-vs-ours scatter (if RL input)
#   figures/shap/<model>/                      - SHAP artefacts
#   models/best_params_<model>.json            - tuned hyperparameters

set -euo pipefail

# ============================================================================
# RUN MODE CONFIGURATION
# Set to "smoke" for testing, or "full" for the complete dataset.
# ============================================================================
RUN_MODE="full"

# ----------------------------------------------------------------------------
# 1. Base Configuration & Paths
# ----------------------------------------------------------------------------
export PROJECT_ROOT="/app" # Da wir im Docker-Container laufen
export DATA_DIR="${PROJECT_ROOT}/data"
export RESULTS_DIR="${PROJECT_ROOT}/results"
export EVAL_DIR="${PROJECT_ROOT}/src/evaluation"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

SEED="${SEED:-42}"

# ----------------------------------------------------------------------------
# 1a. RUN_ID resolution: explicit env var wins, otherwise fall back to the
#     pointer written by generate-dataset.sh. Refuse if neither is set.
# ----------------------------------------------------------------------------
if [ -z "${RUN_ID:-}" ] && [ -f "${RESULTS_DIR}/.current_run" ]; then
    RUN_ID="$(cat "${RESULTS_DIR}/.current_run")"
fi
if [ -z "${RUN_ID:-}" ]; then
    echo "ERROR: No RUN_ID set and ${RESULTS_DIR}/.current_run missing."
    echo "  Run 'make dataset' first, or pass RUN_ID=<id> explicitly."
    exit 1
fi
export RUN_ID

RUN_RESULTS_DIR="${RESULTS_DIR}/${RUN_ID}"
DATASET_DIR="${RUN_RESULTS_DIR}/dataset"
BASELINES_DIR="${RUN_RESULTS_DIR}/baselines"
EVAL_OUT_DIR="${RUN_RESULTS_DIR}/evaluation"
mkdir -p "${EVAL_OUT_DIR}"

echo "========================================================"
echo "RUN_ID: ${RUN_ID}"
echo "  Dataset dir:   ${DATASET_DIR}"
echo "  Baselines dir: ${BASELINES_DIR}"
echo "  Reports dir:   ${EVAL_OUT_DIR}"
echo "========================================================"

# ----------------------------------------------------------------------------
# 2. Mode-Specific Variables
# ----------------------------------------------------------------------------
if [[ "$RUN_MODE" == "smoke" ]]; then
    echo ">>> Running in SMOKE TEST mode <<<"
    DATASET_CSV="${DATASET_DIR}/explanatory_variables_smoke.csv"
    QASM_DIR="${DATA_DIR}/smoke_diverse"
    BASELINES_CSV="${BASELINES_DIR}/qiskit_baselines_smoke.csv"

    # Fast defaults for smoke testing
    N_TRIALS="${N_TRIALS:-2}"
    N_SPLITS="${N_SPLITS:-2}"
    SKIP_SHAP="${SKIP_SHAP:-0}"
    # No train/test holdout in smoke mode: the diverse smoke corpus holds one
    # circuit per algorithm class, so a stratified split leaves an empty test
    # set. Evaluate on the full dataset instead (selection-biased, but smoke
    # runs only check the pipeline executes end-to-end).
    TEST_SIZE="${TEST_SIZE:-0}"
elif [[ "$RUN_MODE" == "full" ]]; then
    echo ">>> Running in FULL DATA mode <<<"
    DATASET_CSV="${DATASET_DIR}/explanatory_variables.csv"
    QASM_DIR="${DATA_DIR}/raw"
    BASELINES_CSV="${BASELINES_DIR}/qiskit_baselines.csv"

    # Production defaults
    N_TRIALS="${N_TRIALS:-50}"
    N_SPLITS="${N_SPLITS:-5}"
    SKIP_SHAP="${SKIP_SHAP:-0}"
    TEST_SIZE="${TEST_SIZE:-0.2}"
else
    echo "Error: RUN_MODE must be set to 'smoke' or 'full'."
    exit 1
fi

# ----------------------------------------------------------------------------
# 3. Input guards — refuse to run if upstream artefacts are missing
# ----------------------------------------------------------------------------
missing=0

if [ ! -f "${DATASET_CSV}" ]; then
    echo "ERROR: Generated dataset missing: ${DATASET_CSV}"
    echo "  Run 'make dataset' (configuration sampling + dataset generation) for RUN_ID=${RUN_ID} first,"
    echo "  or pass a different RUN_ID=<id>."
    missing=1
fi

if [ ! -d "${QASM_DIR}" ]; then
    echo "ERROR: QASM directory missing: ${QASM_DIR}"
    missing=1
elif [ -z "$(ls -A "${QASM_DIR}"/*.qasm 2>/dev/null)" ]; then
    echo "ERROR: QASM directory ${QASM_DIR} contains no *.qasm files."
    missing=1
fi

if [ ! -f "${BASELINES_CSV}" ]; then
    echo "ERROR: Qiskit baselines missing: ${BASELINES_CSV}"
    echo "  Run 'make baselines' for RUN_ID=${RUN_ID} first."
    missing=1
fi

if [ ${missing} -ne 0 ]; then
    exit 1
fi

BASELINES_FLAG=(--baselines-path "${BASELINES_CSV}")

# Optional external RL results (MQT-Predictor). Not a hard requirement — when the
# file is absent the evaluation runs unchanged and just skips the RL comparison.
RL_RESULTS_CSV="${DATA_DIR}/mqt_predictor_data/rl_per_circuit_gatecount.csv"
RL_FLAG=()
if [ -f "${RL_RESULTS_CSV}" ]; then
    echo "INFO: RL results found at ${RL_RESULTS_CSV} — enabling RL comparison."
    RL_FLAG=(--rl-results "${RL_RESULTS_CSV}")
else
    echo "INFO: RL results not found at ${RL_RESULTS_CSV} — skipping RL comparison."
fi

SHAP_FLAG=()
if [ "${SKIP_SHAP}" = "1" ]; then
    echo "INFO: SKIP_SHAP=1 — skipping the SHAP step."
    SHAP_FLAG=(--skip-shap)
fi

# ----------------------------------------------------------------------------
# 4. Evaluation — ML tuning, reports, SHAP
# ----------------------------------------------------------------------------
echo "========================================================"
echo "Evaluation (n_trials=${N_TRIALS}, n_splits=${N_SPLITS}, seed=${SEED})"
echo "========================================================"

python "${EVAL_DIR}/run_evaluation.py" \
    --input "${DATASET_CSV}" \
    --qasm-dir "${QASM_DIR}" \
    --outdir "${EVAL_OUT_DIR}" \
    --n-trials "${N_TRIALS}" \
    --n-splits "${N_SPLITS}" \
    --seed "${SEED}" \
    --test-size "${TEST_SIZE}" \
    "${BASELINES_FLAG[@]}" \
    "${RL_FLAG[@]}" \
    "${SHAP_FLAG[@]}"

echo "ML tuning + reports + SHAP completed! Reports and figures are located in ${EVAL_OUT_DIR}"