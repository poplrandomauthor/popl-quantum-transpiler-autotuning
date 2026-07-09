"""Offline verification using MQT QCEC.

Validates that the optimized OpenQASM circuits remain functionally
equivalent to their raw, unoptimized counterparts after passing through
the machine-learning selected compiler configurations.
"""

import argparse
import csv
import logging
import time
import sys
import multiprocessing
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("qcec_verifier")


def _equivalence_check_worker(
    raw_qasm_path: Path,
    optimized_qasm_path: Path,
    result_queue: multiprocessing.Queue,
):
    """Runs a single QCEC equivalence check inside an isolated child process.

    Args:
        raw_qasm_path: Path to the original, unoptimized QASM file.
        optimized_qasm_path: Path to the optimized QASM file.
        result_queue: Multiprocessing queue to send the outcome back to the parent.
    """
    verification_start_time = time.perf_counter()
    try:
        from qiskit import QuantumCircuit
        from mqt import qcec

        raw_quantum_circuit = QuantumCircuit.from_qasm_file(str(raw_qasm_path))
        optimized_quantum_circuit = QuantumCircuit.from_qasm_file(str(optimized_qasm_path))

        qcec_result = qcec.verify(raw_quantum_circuit, optimized_quantum_circuit)
        equivalence_outcome = qcec_result.equivalence

        result_queue.put({
            "status": "ok",
            "equivalence": str(equivalence_outcome).split(".")[-1],  # e.g., "equivalent_up_to_global_phase"
            "error_msg": "",
            "elapsed_sec": round(time.perf_counter() - verification_start_time, 4),
        })
    except Exception as verification_exception:
        result_queue.put({
            "status": "error",
            "equivalence": "unknown",
            "error_msg": str(verification_exception).replace("\n", " ")[:300],
            "elapsed_sec": round(time.perf_counter() - verification_start_time, 4),
        })


def verify_circuit_pair_with_timeout(
    raw_qasm_path: Path,
    optimized_qasm_path: Path,
    timeout_seconds: float,
) -> dict:
    """Spawns a child process to verify a circuit pair with a strict timeout.

    Args:
        raw_qasm_path: Path to the original QASM file.
        optimized_qasm_path: Path to the optimized QASM file.
        timeout_seconds: Maximum allowed wall-clock time for verification.

    Returns:
        A dictionary containing the verification status, equivalence outcome,
        error message, and elapsed time.
    """
    verification_start_time = time.perf_counter()

    spawn_context = multiprocessing.get_context("spawn")
    result_queue = spawn_context.Queue()
    worker_process = spawn_context.Process(
        target=_equivalence_check_worker,
        args=(raw_qasm_path, optimized_qasm_path, result_queue),
    )

    worker_process.start()
    worker_process.join(timeout_seconds)

    if worker_process.is_alive():
        logger.warning(
            f"Timeout exceeded ({timeout_seconds}s) for {optimized_qasm_path.name}. Killing process."
        )
        worker_process.kill()  # Sends SIGKILL
        worker_process.join()
        return {
            "status": "timeout",
            "equivalence": "unknown",
            "error_msg": f"Exceeded {timeout_seconds}s timeout",
            "elapsed_sec": round(time.perf_counter() - verification_start_time, 4),
        }

    if not result_queue.empty():
        return result_queue.get()

    # Happens if the C++ extension hard-crashes (e.g., Segfault or Out of Memory)
    return {
        "status": "error",
        "equivalence": "unknown",
        "error_msg": "Process crashed unexpectedly (OOM or Segfault)",
        "elapsed_sec": round(time.perf_counter() - verification_start_time, 4),
    }


def main(argv=None):
    """CLI entry point for parallel, sharded circuit verification."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--opt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0, help="Timeout in seconds per verification")
    args = parser.parse_args(argv)

    # Resolve shard output path
    if args.num_shards > 1:
        shard_output_path = (
            args.output.parent / f"{args.output.stem}.part-{args.shard_id:04d}{args.output.suffix}"
        )
    else:
        shard_output_path = args.output

    shard_output_path.parent.mkdir(parents=True, exist_ok=True)
    all_optimized_qasm_files = sorted(args.opt_dir.glob("*.qasm"))

    optimized_qasm_files_for_this_shard = [
        qasm_file
        for file_index, qasm_file in enumerate(all_optimized_qasm_files)
        if file_index % args.num_shards == args.shard_id
    ]

    if not optimized_qasm_files_for_this_shard:
        logger.info("Shard %d has no files to process.", args.shard_id)
        return 0

    csv_header_columns = ["circuit_id", "config_id", "status", "equivalence", "error_msg", "elapsed_sec"]

    with shard_output_path.open("w", newline="") as output_file_handle:
        csv_writer = csv.DictWriter(output_file_handle, fieldnames=csv_header_columns)
        csv_writer.writeheader()

        for optimized_qasm_file in optimized_qasm_files_for_this_shard:
            optimized_file_stem = optimized_qasm_file.stem
            try:
                circuit_id, config_id_string = optimized_file_stem.rsplit("_cfg", 1)
                config_id = int(config_id_string)
            except ValueError:
                logger.warning("Skipping file with unrecognized format: %s", optimized_qasm_file.name)
                continue

            raw_qasm_file = args.raw_dir / f"{circuit_id}.qasm"
            if not raw_qasm_file.exists():
                logger.error("Raw file missing for %s", circuit_id)
                continue

            verification_result = verify_circuit_pair_with_timeout(
                raw_qasm_file, optimized_qasm_file, args.timeout,
            )

            csv_writer.writerow({
                "circuit_id": circuit_id,
                "config_id": config_id,
                "status": verification_result["status"],
                "equivalence": verification_result["equivalence"],
                "error_msg": verification_result["error_msg"],
                "elapsed_sec": verification_result["elapsed_sec"],
            })
            output_file_handle.flush()

    logger.info(
        "Shard %d finished. Processed %d files.",
        args.shard_id, len(optimized_qasm_files_for_this_shard),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
