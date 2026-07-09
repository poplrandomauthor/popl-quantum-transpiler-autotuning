#!/bin/bash
# compute-baselines.sh - Master script for the Qiskit O0..O3 baselines in Docker.
# Structured analogously to generate-dataset.sh.
#
# Produces one row per circuit in RESULTS_DIR/tables/qiskit_baselines.csv with
# the 2-qubit gate count under Qiskit's transpile(optimization_level=k,
# basis_gates=S) for k in {0,1,2,3}. These rows are the headline comparison
# against the ML-picked configurations.
#
# Workload is sharded by circuit_id (CRC32 partition), each shard writes
# '<stem>.part-<NNNN>.csv' independently, no cross-worker coordination.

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
export DP_DIR="${PROJECT_ROOT}/src/data_pipeline"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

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
BASELINES_DIR="${RUN_RESULTS_DIR}/baselines"
mkdir -p "${BASELINES_DIR}"

echo "========================================================"
echo "RUN_ID: ${RUN_ID}"
echo "  Baselines output: ${BASELINES_DIR}"
echo "========================================================"

# ----------------------------------------------------------------------------
# 2. Mode-Specific Variables
# ----------------------------------------------------------------------------
if [[ "$RUN_MODE" == "smoke" ]]; then
    echo ">>> Running in SMOKE TEST mode <<<"
    QASM_DIR="${DATA_DIR}/smoke_diverse"
    OUTPUT_CSV="${BASELINES_DIR}/qiskit_baselines_smoke.csv"
    MERGE_PATTERN="${BASELINES_DIR}/qiskit_baselines_smoke.part-*.csv"
    NUM_SHARDS=80
    MAX_PARALLEL=20
    TIMEOUT_SEC=120
elif [[ "$RUN_MODE" == "full" ]]; then
    echo ">>> Running in FULL DATA mode <<<"
    QASM_DIR="${DATA_DIR}/raw"
    OUTPUT_CSV="${BASELINES_DIR}/qiskit_baselines.csv"
    MERGE_PATTERN="${BASELINES_DIR}/qiskit_baselines.part-*.csv"
    NUM_SHARDS=100
    MAX_PARALLEL=20
    TIMEOUT_SEC=120
else
    echo "Error: RUN_MODE must be set to 'smoke' or 'full'."
    exit 1
fi

# ----------------------------------------------------------------------------
# 3. Qiskit baselines - sharded parallel
# ----------------------------------------------------------------------------
echo "========================================================"
echo "Qiskit O0..O3 baselines ($NUM_SHARDS Shards, max $MAX_PARALLEL parallel)"
echo "========================================================"

seq 0 $((NUM_SHARDS-1)) | xargs -I {} -P $MAX_PARALLEL python "${EVAL_DIR}/qiskit_baselines.py" \
    --qasm-dir "${QASM_DIR}" \
    --output   "${OUTPUT_CSV}" \
    --shard-id {} \
    --num-shards $NUM_SHARDS \
    --timeout  $TIMEOUT_SEC

echo "Alle parallelen Baseline-Shards sind durchgelaufen."

# ----------------------------------------------------------------------------
# 4. Shards merging
# ----------------------------------------------------------------------------
echo "========================================================"
echo "Merging Baseline Shards"
echo "========================================================"

python "${DP_DIR}/merge_shards.py" \
    --pattern "${MERGE_PATTERN}" \
    --output  "${OUTPUT_CSV}"

echo "Qiskit baselines calculated! Results at: ${OUTPUT_CSV}"