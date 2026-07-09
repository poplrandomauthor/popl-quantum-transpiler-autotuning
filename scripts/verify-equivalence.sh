#!/bin/bash
# verify-equivalence.sh - Equivalence-checks optimized QASM files using mqt.qcec.

set -euo pipefail

RUN_MODE="smoke"

export PROJECT_ROOT="/app"
export DATA_DIR="${PROJECT_ROOT}/data"
export RESULTS_DIR="${PROJECT_ROOT}/results"
export VERIFY_DIR="${PROJECT_ROOT}/src/verification"
export DP_DIR="${PROJECT_ROOT}/src/data_pipeline"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

if [ -z "${RUN_ID:-}" ] && [ -f "${RESULTS_DIR}/.current_run" ]; then
    RUN_ID="$(cat "${RESULTS_DIR}/.current_run")"
fi
if [ -z "${RUN_ID:-}" ]; then
    echo "ERROR: No RUN_ID set."
    exit 1
fi
export RUN_ID

RUN_RESULTS_DIR="${RESULTS_DIR}/${RUN_ID}"
QASM_OPT_DIR="${RUN_RESULTS_DIR}/optimized_qasm"
VERIFY_OUT_DIR="${RUN_RESULTS_DIR}/verification"
mkdir -p "${VERIFY_OUT_DIR}"

if [[ "$RUN_MODE" == "smoke" ]]; then
    QASM_RAW_DIR="${DATA_DIR}/smoke_diverse"
    NUM_SHARDS=80
    MAX_PARALLEL=20
    TIMEOUT_SEC=120
else
    QASM_RAW_DIR="${DATA_DIR}/raw"
    NUM_SHARDS=100
    MAX_PARALLEL=20
    TIMEOUT_SEC=120
fi

OUTPUT_CSV="${VERIFY_OUT_DIR}/verification_results.csv"
MERGE_PATTERN="${VERIFY_OUT_DIR}/verification_results.part-*.csv"

if [ ! -d "${QASM_OPT_DIR}" ]; then
    echo "ERROR: Optimized QASM directory not found: ${QASM_OPT_DIR}"
    echo "Make sure dataset generation was run with SAVE_QASM=true."
    exit 1
fi

echo "========================================================"
echo "Verification ($NUM_SHARDS Shards, max $MAX_PARALLEL parallel, Timeout ${TIMEOUT_SEC}s)"
echo "========================================================"

seq 0 $((NUM_SHARDS-1)) | xargs -I {} -P $MAX_PARALLEL python "${VERIFY_DIR}/verify_qcec.py" \
    --raw-dir "${QASM_RAW_DIR}" \
    --opt-dir "${QASM_OPT_DIR}" \
    --output  "${OUTPUT_CSV}" \
    --shard-id {} \
    --num-shards $NUM_SHARDS \
    --timeout $TIMEOUT_SEC

echo "========================================================"
echo "Merging Verification Shards"
echo "========================================================"

python "${DP_DIR}/merge_shards.py" \
    --pattern "${MERGE_PATTERN}" \
    --output  "${OUTPUT_CSV}"

echo "Verification complete! Results saved to ${OUTPUT_CSV}"