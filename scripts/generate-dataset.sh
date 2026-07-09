#!/bin/bash
# generate-dataset.sh - Master script for configuration sampling + dataset generation in Docker.
# Supports both "smoke" (quick test) and "full" (production run) modes.

set -euo pipefail

# ============================================================================
# RUN MODE CONFIGURATION
# Set to "smoke" for testing, or "full" for the complete dataset.
# ============================================================================
RUN_MODE="full"
SAVE_QASM="true"

# ----------------------------------------------------------------------------
# 1. Base Configuration & Paths
# ----------------------------------------------------------------------------
export PROJECT_ROOT="/app"
export DATA_DIR="${PROJECT_ROOT}/data"
export RESULTS_DIR="${PROJECT_ROOT}/results"
export TOOLS_DIR="${PROJECT_ROOT}/tools"
export SRC_DIR="${PROJECT_ROOT}/src/data_pipeline"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

RUN_ID="${RUN_ID:-$(python3 -c 'import secrets, datetime; print(datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))')}"
export RUN_ID

RUN_RESULTS_DIR="${RESULTS_DIR}/${RUN_ID}"
CONFIG_DIR="${RUN_RESULTS_DIR}/configurations"
DATASET_DIR="${RUN_RESULTS_DIR}/dataset"
QASM_OPT_DIR="${RUN_RESULTS_DIR}/optimized_qasm"
mkdir -p "${CONFIG_DIR}" "${DATASET_DIR}"

echo "========================================================"
echo "RUN_ID: ${RUN_ID}"
echo "  Configurations: ${CONFIG_DIR}"
echo "  Dataset output: ${DATASET_DIR}"
echo "  Results root:   ${RUN_RESULTS_DIR}"
echo "========================================================"

UVL_FILE="${DATA_DIR}/feature_model/optimization-stage.uvl"
XML_FILE="${CONFIG_DIR}/optimization-stage.xml"
COMPILED_CSV="${CONFIG_DIR}/compiled_configurations_t3.csv"
YASA_JAR="${TOOLS_DIR}/yasa-sampler.jar"

# ----------------------------------------------------------------------------
# 2. Mode-Specific Variables
# ----------------------------------------------------------------------------
if [[ "$RUN_MODE" == "smoke" ]]; then
    QASM_DIR="${DATA_DIR}/smoke_diverse"
    OUTPUT_CSV="${DATASET_DIR}/explanatory_variables_smoke.csv"
    MERGE_PATTERN="${DATASET_DIR}/explanatory_variables_smoke.part-*.csv"
    NUM_SHARDS=80
    MAX_PARALLEL=20
    TIMEOUT_SEC=120
elif [[ "$RUN_MODE" == "full" ]]; then
    QASM_DIR="${DATA_DIR}/raw"
    OUTPUT_CSV="${DATASET_DIR}/explanatory_variables.csv"
    MERGE_PATTERN="${DATASET_DIR}/explanatory_variables.part-*.csv"
    NUM_SHARDS=100
    MAX_PARALLEL=20
    TIMEOUT_SEC=120
else
    echo "Error: RUN_MODE must be set to 'smoke' or 'full'."
    exit 1
fi

SAVE_QASM_DIR=""
if [[ "${SAVE_QASM}" == "true" ]]; then
    SAVE_QASM_DIR="${QASM_OPT_DIR}"
    mkdir -p "${SAVE_QASM_DIR}"
    echo "  QASM saving is ENABLED. Output: ${SAVE_QASM_DIR}"
else
    echo "  QASM saving is DISABLED."
fi

# Per-run manifest so we can tell experiments apart six months from now.
cat > "${RUN_RESULTS_DIR}/manifest.json" <<EOF
{
  "run_id": "${RUN_ID}",
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "run_mode": "${RUN_MODE}",
  "qasm_dir": "${QASM_DIR}",
  "num_shards": ${NUM_SHARDS},
  "timeout_sec": ${TIMEOUT_SEC},
  "saved_qasm": ${SAVE_QASM}
}
EOF

# ----------------------------------------------------------------------------
# 3. Configuration Sampling
# ----------------------------------------------------------------------------
echo "========================================================"
echo "Configuration Sampling (YASA)"
echo "========================================================"

python "${SRC_DIR}/generate_samples.py" --uvl "${UVL_FILE}" --jar "${YASA_JAR}" --out "${COMPILED_CSV}" --xml-out "${XML_FILE}" -t 3

echo "Configuration Sampling completed."

# ----------------------------------------------------------------------------
# 4. Dataset Generation (parallel via xargs)
# ----------------------------------------------------------------------------
echo "========================================================"
echo "Dataset Generation ($NUM_SHARDS Shards, max $MAX_PARALLEL parallel)"
echo "========================================================"

if [[ "$RUN_MODE" == "smoke" ]]; then
    echo "--- DOCKER DEBUGGING ---"
    echo "Contents of /app/data:"
    ls -la /app/data/
    echo "Contents of /app/data/smoke_diverse:"
    ls -la /app/data/smoke_diverse/ || echo "Folder smoke_diverse does not exist in the container!"
    echo "------------------------"
fi

# seq generates the IDs from 0 to (NUM_SHARDS-1).
# xargs starts the processes in parallel in the background.
seq 0 $((NUM_SHARDS-1)) | xargs -I {} -P $MAX_PARALLEL python "${SRC_DIR}/dataset_generator.py" \
    --qasm-dir "${QASM_DIR}" \
    --configs  "${COMPILED_CSV}" \
    --output   "${OUTPUT_CSV}" \
    --shard-id {} \
    --num-shards $NUM_SHARDS \
    --timeout  $TIMEOUT_SEC \
    ${SAVE_QASM_DIR:+--save-qasm-dir "$SAVE_QASM_DIR"}

echo "All parallel shards have finished."

# ----------------------------------------------------------------------------
# 5. Merging Shards
# ----------------------------------------------------------------------------
echo "========================================================"
echo "Merging Shards"
echo "========================================================"

python "${PROJECT_ROOT}/src/data_pipeline/merge_shards.py" \
    --pattern "${MERGE_PATTERN}" \
    --output  "${OUTPUT_CSV}"

# Update pointer — downstream stages (baselines, evaluation) pick this up
# unless the caller overrides RUN_ID explicitly.
echo "${RUN_ID}" > "${RESULTS_DIR}/.current_run"

echo "Experiment successfully completed!"
echo "  RUN_ID:        ${RUN_ID}"
echo "  Dataset:       ${OUTPUT_CSV}"
echo "  Current run:   ${RESULTS_DIR}/.current_run -> ${RUN_ID}"