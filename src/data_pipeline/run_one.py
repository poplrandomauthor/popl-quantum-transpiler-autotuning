"""Subprocess worker for isolated quantum circuit compilation.

This worker allows the main pipeline to enforce timeouts.
Because Qiskit relies on compiled Rust extensions that ignore Python signals
a hanging pass cannot be interrupted safely. Running
evaluations in this subprocess allows the parent to issue a SIGKILL if needed.

The worker communicates with the parent using a line-based JSON protocol
over stdin and stdout. It catches all Qiskit and Rust exceptions, returning
them as failure responses so the worker process survives bad configurations.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any

# Route all logs strictly to stderr.
# Because stdout is the JSON communication channel, any non-JSON text
# written to stdout would instantly corrupt the parent-child protocol.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s run_one[%(process)d]: %(message)s",
)
logger = logging.getLogger("run_one")


def _fatal(exception_instance: BaseException) -> bool:
    return isinstance(exception_instance, (KeyboardInterrupt, SystemExit))


def _short(exception_instance: BaseException) -> str:
    exception_string = f"{type(exception_instance).__name__}: {exception_instance}"
    return exception_string.replace("\n", " ").replace("\r", " ").replace('"', "'")[:500]


def _send(response: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(response) + "\n")
    sys.stdout.flush()


def main() -> int:
    from qiskit import qasm2

    from data_pipeline.baseline import (
        build_translation_pass_manager,
        count_two_qubit_gates,
    )
    from data_pipeline.explanatory_variables_calculator import load_qasm_circuit
    from transpiler.pass_manager_builder import build_pass_manager, get_pass_names

    logger.info("Worker started; waiting for commands on stdin.")

    loaded_quantum_circuit = None
    basis_translation_pass_manager = None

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

        if cmd == "load":
            qasm_path = msg.get("qasm_path")
            target_gate_basis_tuple = tuple(msg.get("target_basis", []))
            logger.info("Loading circuit from %s", qasm_path)
            t_load = time.perf_counter()
            try:
                loaded_quantum_circuit = load_qasm_circuit(qasm_path)
                basis_translation_pass_manager = build_translation_pass_manager(target_gate_basis_tuple)
                translated_baseline_circuit = basis_translation_pass_manager.run(loaded_quantum_circuit.copy())
                baseline_two_qubit_gate_count = float(count_two_qubit_gates(translated_baseline_circuit))
                logger.info(
                    "Circuit loaded and baseline computed: baseline_2q_gate_count=%.0f (%.2fs)",
                    baseline_two_qubit_gate_count, time.perf_counter() - t_load,
                )
                _send({"ok": True, "baseline_2q_gate_count": baseline_two_qubit_gate_count})
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("Load/baseline failed: %s", _short(exc))
                loaded_quantum_circuit = None
                basis_translation_pass_manager = None
                _send({"ok": False, "status": "baseline_error",
                       "error_msg": _short(exc)})
            continue

        if cmd == "run":
            if loaded_quantum_circuit is None or basis_translation_pass_manager is None:
                logger.warning("Received 'run' before a successful 'load'; refusing.")
                _send({"ok": False, "status": "protocol_error",
                       "error_msg": "run received before successful load"})
                continue

            active_qiskit_passes_dict = msg.get("active_qiskit_passes", {})
            config_id = msg.get("config_id")
            qasm_out_path = msg.get("qasm_out_path")
            configuration_logging_prefix = f"cfg {config_id}" if config_id is not None else "config"
            t0 = time.perf_counter()
            # optimize_sec = build + optimization PM; translate_sec = translation PM.
            optimize_sec = 0.0
            translate_sec = 0.0

            try:
                custom_optimization_pass_manager = build_pass_manager(active_qiskit_passes_dict)
                configured_pass_names_list = get_pass_names(custom_optimization_pass_manager.to_flow_controller())
                logger.info("Config %s passes (%d): %s",
                            config_id if config_id is not None else "?",
                            len(configured_pass_names_list), configured_pass_names_list)
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("%s PM build failed: %s", configuration_logging_prefix, _short(exc))
                build_elapsed = time.perf_counter() - t0
                _send({"ok": False, "status": "pm_error",
                       "error_msg": f"build: {_short(exc)}",
                       "elapsed_sec": build_elapsed,
                       "optimize_sec": build_elapsed,
                       "translate_sec": 0.0})
                continue

            try:
                logger.info(">>> running optimization PM for %s", configuration_logging_prefix)
                optimized_quantum_circuit = custom_optimization_pass_manager.run(loaded_quantum_circuit)
                optimize_sec = time.perf_counter() - t0
                logger.info("<<< finished optimization PM for %s (%.2fs)",
                            configuration_logging_prefix, optimize_sec)
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("%s optimization PM failed: %s", configuration_logging_prefix, _short(exc))
                optimize_sec = time.perf_counter() - t0
                _send({"ok": False, "status": "pm_error",
                       "error_msg": f"run: {_short(exc)}",
                       "elapsed_sec": optimize_sec,
                       "optimize_sec": optimize_sec,
                       "translate_sec": 0.0})
                continue

            try:
                logger.info(">>> running translation PM for %s", configuration_logging_prefix)
                t_trans = time.perf_counter()
                fully_translated_optimized_circuit = basis_translation_pass_manager.run(optimized_quantum_circuit)
                translate_sec = time.perf_counter() - t_trans
                logger.info("<<< finished translation PM for %s (%.2fs)",
                            configuration_logging_prefix, translate_sec)
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("%s translation PM failed: %s", configuration_logging_prefix, _short(exc))
                translate_sec = time.perf_counter() - t_trans
                _send({"ok": False, "status": "translation_error",
                       "error_msg": _short(exc),
                       "elapsed_sec": optimize_sec + translate_sec,
                       "optimize_sec": optimize_sec,
                       "translate_sec": translate_sec})
                continue

            try:
                optimized_two_qubit_gate_count = float(count_two_qubit_gates(fully_translated_optimized_circuit))
            except BaseException as exc:
                if _fatal(exc):
                    raise
                logger.warning("%s 2q-gate count failed: %s", configuration_logging_prefix, _short(exc))
                _send({"ok": False, "status": "translation_error",
                       "error_msg": f"count: {_short(exc)}",
                       "elapsed_sec": optimize_sec + translate_sec,
                       "optimize_sec": optimize_sec,
                       "translate_sec": translate_sec})
                continue

            if qasm_out_path:
                try:
                    parent_dir = os.path.dirname(qasm_out_path)
                    if parent_dir:
                        os.makedirs(parent_dir, exist_ok=True)
                    qasm2.dump(fully_translated_optimized_circuit, qasm_out_path)
                except BaseException as exc:
                    if _fatal(exc):
                        raise
                    logger.warning("%s QASM persistence failed: %s",
                                   configuration_logging_prefix, _short(exc))

            elapsed = optimize_sec + translate_sec
            logger.info("%s done: optimized_2q_gate_count=%.0f (elapsed=%.2fs, opt=%.2fs, trans=%.2fs)",
                        configuration_logging_prefix, optimized_two_qubit_gate_count,
                        elapsed, optimize_sec, translate_sec)
            _send({"ok": True, "status": "ok",
                   "optimized_2q_gate_count": optimized_two_qubit_gate_count,
                   "elapsed_sec": elapsed,
                   "optimize_sec": optimize_sec,
                   "translate_sec": translate_sec})
            continue

        logger.warning("Unknown command: %r", cmd)
        _send({"ok": False, "status": "protocol_error",
               "error_msg": f"unknown cmd: {cmd!r}"})

    logger.info("stdin closed; worker exiting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
