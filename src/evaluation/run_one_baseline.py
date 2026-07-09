"""Subprocess worker for Qiskit baseline computations.

This script calculates 2-qubit gate counts using Qiskit's hardware-agnostic
preset init stage (optimization levels 0-3, no target/basis/coupling) followed
by a fixed translation to basis S. It runs as an isolated subprocess to allow the
parent process to enforce strict wall-clock timeouts via SIGKILL. This is
necessary because Qiskit's compiled Rust extensions ignore standard Python
timeout signals.

The worker communicates with the parent using a line-based JSON protocol
over stdin and stdout, while routing all logs to stderr to prevent
corrupting the communication channel.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s run_one_baseline[%(process)d]: %(message)s",
)
logger = logging.getLogger("run_one_baseline")


def _fatal(exc: BaseException) -> bool:
    return isinstance(exc, (KeyboardInterrupt, SystemExit))


def _short(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text.replace("\n", " ").replace("\r", " ").replace('"', "'")[:500]


def _send(response: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(response) + "\n")
    sys.stdout.flush()


def main() -> int:
    """Main event loop for the baseline subprocess worker.

        Listens on stdin for JSON-encoded commands ('run', 'exit'). Catches
        all Qiskit and Rust-level exceptions to ensure the worker survives
        bad circuits without forcing the parent to restart the Python interpreter.

        Returns:
            Exit code (0 for clean termination).
    """
    from data_pipeline.baseline import build_translation_pass_manager, init_stage_two_qubit_counts
    from data_pipeline.explanatory_variables_calculator import load_qasm_circuit

    # Silence Qiskit's pass-level INFO logs (same as the parent CLI).
    logging.getLogger("qiskit").setLevel(logging.WARNING)

    logger.info("Baseline worker started; waiting for commands on stdin.")

    # Translation PassManagers are circuit-independent; build once per basis and reuse.
    translation_pass_manager_cache: dict[tuple, object] = {}

    def _get_translation_pass_manager(basis_key: tuple):
        cached = translation_pass_manager_cache.get(basis_key)
        if cached is None:
            cached = build_translation_pass_manager(basis_key)
            translation_pass_manager_cache[basis_key] = cached
        return cached

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.warning("Received non-JSON line: %s", _short(exc))
            _send({"ok": False, "status": "protocol_error",
                   "error_msg": f"bad json: {exc}"})
            continue

        cmd = msg.get("cmd")

        if cmd == "exit":
            logger.info("Exit requested; shutting down.")
            _send({"ok": True})
            return 0

        if cmd == "run":
            qasm_path = msg.get("qasm_path")
            target_basis_gates_list = list(msg.get("basis_gates", []))
            optimization_levels = [int(lv) for lv in msg.get("levels", [0, 1, 2, 3])]
            seed = int(msg.get("seed", 42))

            t0 = time.perf_counter()
            try:
                circuit = load_qasm_circuit(qasm_path)
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("Load failed for %s: %s", qasm_path, _short(exc))
                _send({"ok": False, "status": "error",
                       "error_msg": f"load: {_short(exc)}",
                       "elapsed_sec": time.perf_counter() - t0})
                continue

            # Baseline = Qiskit's hardware-agnostic init stage per level, then collapse
            # to basis S with the same translation PM used for the dataset, then count 2q.
            translation_pass_manager = _get_translation_pass_manager(tuple(target_basis_gates_list))
            try:
                logger.info(">>> init-stage baselines O%s on %s", optimization_levels, qasm_path)
                counts_by_level, seconds_by_level = init_stage_two_qubit_counts(
                    circuit, optimization_levels,
                    translation_pass_manager=translation_pass_manager,
                    approximation_degree=1.0, seed=seed,
                )
                logger.info("<<< init-stage baselines done on %s", qasm_path)
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("init-stage baseline failed for %s: %s", qasm_path, _short(exc))
                _send({"ok": False, "status": "error",
                       "error_msg": _short(exc),
                       "elapsed_sec": time.perf_counter() - t0})
                continue

            _send({"ok": True, "status": "ok",
                   "counts": {str(lv): counts_by_level[lv] for lv in optimization_levels},
                   "times": {str(lv): seconds_by_level[lv] for lv in optimization_levels},
                   "elapsed_sec": time.perf_counter() - t0})
            continue

        logger.warning("Unknown command: %r", cmd)
        _send({"ok": False, "status": "protocol_error",
               "error_msg": f"unknown cmd: {cmd!r}"})

    logger.info("stdin closed; worker exiting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
