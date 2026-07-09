"""Orchestrates the generation of the ML training dataset.

This script processes pairs of quantum circuits and compiler configurations.
It evaluates a baseline circuit and an optimized circuit, calculates their
optimization ratio, and saves the results to a CSV.

It handles edge cases (like zero-gate circuits), allows timeouts
It is safely restartable and will resume from the last completed row.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from qiskit import QuantumCircuit, qasm2

from data_pipeline.baseline import (
    TARGET_BASIS,
    build_translation_pass_manager,
    count_two_qubit_gates,
)
from data_pipeline.config_loader import Configuration, load_configurations
from data_pipeline.explanatory_variables_calculator import (
    get_explanatory_variables,
    load_qasm_circuit,
)
from data_pipeline.progress import HeartbeatReporter
from data_pipeline.shard_utils import (
    SubprocessWorker,
    belongs_to_shard,
    is_fatal as _is_fatal,
    load_completed_keys,
    open_appendable_csv_writer,
    repair_torn_last_row,
    shard_output_path,
    short_exc as _short_exc,
)
from transpiler.pass_manager_builder import (
    CustomPassManagerBuilder,
    build_pass_manager,
    get_pass_names,
)

logging.basicConfig(
    level=logging.WARNING, # INFO or WARNING
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("dataset_generator")


# Status constants
STATUS_OK = "ok"
STATUS_TRIVIAL_BASELINE = "trivial_baseline"
STATUS_PASS_MANAGER_ERROR = "pm_error"
STATUS_TRANSLATION_ERROR = "translation_error"
STATUS_BASELINE_ERROR = "baseline_error"
STATUS_TIMEOUT = "timeout"


def _dataset_resume_key(row: dict[str, str]) -> tuple[str, int] | None:
    """Resume key for the dataset CSV: the (circuit_id, config_id) pair.

    Returns None for rows missing either id or with a non-integer config_id,
    so malformed rows are skipped during the append-mode resume scan.
    """
    circuit_id = row.get("circuit_id")
    config_id = row.get("config_id")
    if circuit_id is None or config_id is None:
        return None
    try:
        return (circuit_id, int(config_id))
    except ValueError:
        return None


@dataclass
class BaselineResult:
    baseline_2q_gate_count: float       # float, may be NaN on failure
    status: str              # STATUS_OK | STATUS_BASELINE_ERROR
    error_msg: str = ""


@dataclass
class OptimizationResult:
    optimized_2q_gate_count: float
    status: str
    error_msg: str = ""
    elapsed_sec: float = 0.0       # total = optimize_sec + translate_sec
    optimize_sec: float = 0.0      # build + custom optimization PassManager
    translate_sec: float = 0.0     # translation PassManager (collapse to basis S)


class _SubprocessWorker(SubprocessWorker):
    """Runs a single configuration inside a long-lived subprocess.

    Qiskit's compiled Rust passes ignore Python signals. This means standard
    thread timeouts or signal.alarm() will not stop a hanging pass. Running
    the config in a subprocess allows the parent to enforce
    timeout via SIGKILL.
    """

    # We allow loading a circuit to take slightly longer than running it.
    LOAD_TIMEOUT_MULT = 3.0
    LOAD_TIMEOUT_FLOOR = 300.0

    def __init__(self, target_basis: tuple[str, ...], per_config_timeout: float):
        super().__init__("data_pipeline.run_one", reader_name="run_one-reader")
        self.target_basis = tuple(target_basis)
        self.per_config_timeout = float(per_config_timeout)

    def load_circuit(self, qasm_path: Path) -> dict | None:
        load_timeout = max(
            self.LOAD_TIMEOUT_MULT * self.per_config_timeout,
            self.LOAD_TIMEOUT_FLOOR,
        )
        if not self._send({
            "cmd": "load",
            "qasm_path": str(qasm_path),
            "target_basis": list(self.target_basis),
        }):
            return None
        return self._recv(load_timeout)

    def run_config(
        self,
        concrete_config: dict,
        config_id: int | None = None,
        qasm_out_path: Path | None = None,
    ) -> dict | None:
        msg: dict = {"cmd": "run", "active_qiskit_passes": concrete_config}
        if config_id is not None:
            msg["config_id"] = config_id
        if qasm_out_path is not None:
            msg["qasm_out_path"] = str(qasm_out_path)
        if not self._send(msg):
            return None
        return self._recv(self.per_config_timeout)


class DatasetGenerator:
    """Dataset generation orchestrator.

    Args:
        qasm_dir: Directory containing the MQTBench QASM circuits.
        configs_csv: Path to the compiled YASA configuration CSV.
        output_csv: Path where the dataset will be written.
        target_basis: Target hardware basis gates.
        max_circuits: Optional limit for debugging.
        seed: RNG seed for reproducible library sampling.
        shard_id: ID of the current worker (for cluster parallelism).
        num_shards: Total number of parallel workers.
        timeout_sec: Wall-clock budget per config. If exceeded, the config is skipped.
        save_qasm_dir: Optional directory to persist translated OpenQASM circuits.
    """

    def __init__(
        self,
        qasm_dir: Path,
        configs_csv: Path,
        output_csv: Path,
        *,
        target_basis: Iterable[str] = TARGET_BASIS,
        max_circuits: int | None = None,
        seed: int = 42,
        shard_id: int = 0,
        num_shards: int = 1,
        timeout_sec: float | None = None,
        save_qasm_dir: Path | None = None,
    ) -> None:
        if num_shards < 1:
            raise ValueError(f"num_shards must be >= 1, got {num_shards}")
        if not (0 <= shard_id < num_shards):
            raise ValueError(
                f"shard_id must satisfy 0 <= shard_id < num_shards; "
                f"got shard_id={shard_id}, num_shards={num_shards}"
            )
        if timeout_sec is not None and timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")

        self.qasm_dir = qasm_dir
        self.configs_csv = configs_csv
        self.output_csv = shard_output_path(output_csv, shard_id, num_shards)
        self.target_basis = tuple(target_basis)
        self.max_circuits = max_circuits
        self.seed = seed
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.timeout_sec = timeout_sec
        self.save_qasm_dir = save_qasm_dir

        # These three are populated by _prepare().
        self.configurations: list[Configuration] = []
        self.ordered_pass_names: list[str] = []
        self.basis_translation_pass_manager = None  # qiskit PassManager

        self.completed_circuit_config_pairs: set[tuple[str, int]] = set()
        self._header_written: bool = False
        self._interrupted: bool = False

    def _prepare(self) -> None:
        if not self.qasm_dir.exists():
            raise FileNotFoundError(f"QASM directory not found: {self.qasm_dir}")

        random.seed(self.seed)
        np.random.seed(self.seed)

        # Pre-compute a stable alphabetical order of concrete passes.
        # This guarantees boolean feature columns align correctly in the CSV.
        self.configurations = load_configurations(self.configs_csv)
        self.ordered_pass_names = sorted(CustomPassManagerBuilder.PASS_MAP.keys())
        logger.info(
            "Using %d concrete pass columns in stable alphabetical order.",
            len(self.ordered_pass_names),
        )

        # Translation stage (shared across all circuits and configurations).
        self.basis_translation_pass_manager = build_translation_pass_manager(self.target_basis)

        if self.save_qasm_dir is not None:
            self.save_qasm_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Persisting optimized QASM circuits to %s", self.save_qasm_dir)

        # Resume logic
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        if self.num_shards > 1:
            logger.info(
                "Shard %d/%d — writing to %s",
                self.shard_id, self.num_shards, self.output_csv,
            )
        if self.timeout_sec is not None:
            logger.info(
                "Per-config timeout: %.1fs (configs run in a subprocess; "
                "killed and marked 'timeout' if exceeded).",
                self.timeout_sec,
            )
        if self.output_csv.exists() and self.output_csv.stat().st_size > 0:
            # If a previous run crashed mid-write, the last row might be incomplete.
            # This breaks CSV parsers and masks completed pairs. We truncate any torn rows.
            repair_torn_last_row(self.output_csv)
            self._header_written = True
            self.completed_circuit_config_pairs = load_completed_keys(
                self.output_csv, _dataset_resume_key,
            )
            logger.info(
                "Resume: %d (circuit, config) pairs already present in %s",
                len(self.completed_circuit_config_pairs),
                self.output_csv,
            )
        else:
            self._header_written = False
            self.completed_circuit_config_pairs = set()

        def _handler(signum, _frame):  # noqa: ANN001
            logger.warning("Caught signal %s; finishing current row then exiting.", signum)
            self._interrupted = True
        signal.signal(signal.SIGINT, _handler)
        try:
            signal.signal(signal.SIGTERM, _handler)
        except (AttributeError, ValueError):
            pass

    def _measure_baseline(self, circuit):  # type: ignore[override]
        """Translates a copy of the circuit into the target basis and counts 2q gates."""
        try:
            translated_circuit = self.basis_translation_pass_manager.run(circuit.copy())
            two_qubit_gate_count = count_two_qubit_gates(translated_circuit)
            return BaselineResult(baseline_2q_gate_count=float(two_qubit_gate_count), status=STATUS_OK)
        except BaseException as exc:  # noqa: BLE001 — catches Rust panics too
            if _is_fatal(exc):
                raise
            logger.warning("Baseline measurement failed: %s", exc)
            return BaselineResult(
                baseline_2q_gate_count=float("nan"),
                status=STATUS_BASELINE_ERROR,
                error_msg=_short_exc(exc),
            )

    def _measure_configuration(
        self,
        circuit,
        configuration,
        qasm_out_path: Path | None = None,
    ):  # type: ignore[override]
        """Applies a custom PassManager to the circuit, translates it, and counts 2q gates."""
        start_time = time.perf_counter()
        optimize_sec = 0.0
        translate_sec = 0.0

        try:
            custom_optimization_pass_manager = build_pass_manager(configuration.active_qiskit_passes)
            pass_names = get_pass_names(custom_optimization_pass_manager.to_flow_controller())
            logger.info("Config %d passes (%d): %s",
                        configuration.config_id, len(pass_names), pass_names)
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            optimize_sec = time.perf_counter() - start_time
            return OptimizationResult(
                optimized_2q_gate_count=float("nan"),
                status=STATUS_PASS_MANAGER_ERROR,
                error_msg=f"build: {_short_exc(exc)}",
                elapsed_sec=optimize_sec,
                optimize_sec=optimize_sec,
            )

        try:
            logger.info(">>> running optimization PM for cfg %d", configuration.config_id)
            optimized_circuit = custom_optimization_pass_manager.run(circuit)
            optimize_sec = time.perf_counter() - start_time
            logger.info("<<< finished optimization PM for cfg %d", configuration.config_id)
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            optimize_sec = time.perf_counter() - start_time
            return OptimizationResult(
                optimized_2q_gate_count=float("nan"),
                status=STATUS_PASS_MANAGER_ERROR,
                error_msg=f"run: {_short_exc(exc)}",
                elapsed_sec=optimize_sec,
                optimize_sec=optimize_sec,
            )

        translation_start_time = time.perf_counter()
        try:
            logger.info(">>> running translation PM")
            translated_circuit = self.basis_translation_pass_manager.run(optimized_circuit)
            translate_sec = time.perf_counter() - translation_start_time
            logger.info("<<< finished translation PM")
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            translate_sec = time.perf_counter() - translation_start_time
            return OptimizationResult(
                optimized_2q_gate_count=float("nan"),
                status=STATUS_TRANSLATION_ERROR,
                error_msg=_short_exc(exc),
                elapsed_sec=optimize_sec + translate_sec,
                optimize_sec=optimize_sec,
                translate_sec=translate_sec,
            )

        if qasm_out_path is not None:
            try:
                qasm_out_path.parent.mkdir(parents=True, exist_ok=True)
                qasm2.dump(translated_circuit, str(qasm_out_path))
            except BaseException as exc:
                if _is_fatal(exc):
                    raise
                logger.warning(
                    "cfg %d QASM persistence failed: %s",
                    configuration.config_id, _short_exc(exc),
                )

        try:
            two_qubit_gate_count = count_two_qubit_gates(translated_circuit)
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            return OptimizationResult(
                optimized_2q_gate_count=float("nan"),
                status=STATUS_TRANSLATION_ERROR,
                error_msg=f"count: {_short_exc(exc)}",
                elapsed_sec=optimize_sec + translate_sec,
                optimize_sec=optimize_sec,
                translate_sec=translate_sec,
            )

        return OptimizationResult(
            optimized_2q_gate_count=float(two_qubit_gate_count),
            status=STATUS_OK,
            elapsed_sec=optimize_sec + translate_sec,
            optimize_sec=optimize_sec,
            translate_sec=translate_sec,
        )

    def _build_header(self, explanatory_keys: list[str]) -> list[str]:
        return [
            "circuit_id",
            "config_id",
            *explanatory_keys,
            *self.ordered_pass_names,
            "raw_config_json",
            "baseline_2q_gate_count",
            "optimized_2q_gate_count",
            "optimization_ratio",
            "status",
            "error_msg",
            "elapsed_sec",
            "optimize_sec",
            "translate_sec",
        ]

    def _build_row(
        self,
        *,
        circuit_id: str,
        configuration: Configuration,
        explanatory_vars: dict[str, float],
        baseline_cx: float,
        optimized_cx: float,
        status: str,
        error_msg: str,
        elapsed_sec: float,
        optimize_sec: float,
        translate_sec: float,
    ) -> dict[str, Any]:
        optimization_ratio, final_status = _compute_ratio_and_status(baseline_cx, optimized_cx, status)

        row: dict[str, Any] = {
            "circuit_id": circuit_id,
            "config_id": configuration.config_id,
        }
        # Explanatory variables in the order used for the header.
        for variable_name, variable_value in explanatory_vars.items():
            row[variable_name] = variable_value
        # Concrete pass bools (stable alphabetical order)
        for pass_name in self.ordered_pass_names:
            row[pass_name] = bool(configuration.active_qiskit_passes.get(pass_name, False))
        # JSON dump of the raw_cell_string YASA row (incl. abstract parents)
        row["raw_config_json"] = json.dumps(
            configuration.full_yasa_feature_state, sort_keys=True, separators=(",", ":")
        )
        row["baseline_2q_gate_count"] = baseline_cx
        row["optimized_2q_gate_count"] = optimized_cx
        row["optimization_ratio"] = optimization_ratio
        row["status"] = final_status
        row["error_msg"] = error_msg
        row["elapsed_sec"] = round(elapsed_sec, 4)
        row["optimize_sec"] = round(optimize_sec, 4)
        row["translate_sec"] = round(translate_sec, 4)
        return row

    def _open_writer(self, header: list[str]):
        """Open the output CSV for resumable writing (append + header-if-new)."""
        output_file, writer = open_appendable_csv_writer(
            self.output_csv, header, header_already_written=self._header_written,
        )
        self._header_written = True
        return output_file, writer

    def _baseline_via_worker(
        self, worker: _SubprocessWorker, qasm_path: Path,
    ) -> BaselineResult:
        """Drive the subprocess worker to load the circuit + report baseline_2q_gate_count.

        Responsible for (re)starting the subprocess if it died on a previous
        timeout, so the caller just sees a BaselineResult regardless.
        """
        try:
            worker.ensure_alive()
        except Exception as exc:
            return BaselineResult(
                baseline_2q_gate_count=float("nan"),
                status=STATUS_BASELINE_ERROR,
                error_msg=f"worker spawn: {_short_exc(exc)}",
            )
        response = worker.load_circuit(qasm_path)
        if response is None:
            return BaselineResult(
                baseline_2q_gate_count=float("nan"),
                status=STATUS_BASELINE_ERROR,
                error_msg="subprocess load timed out or exited",
            )
        if not response.get("ok"):
            return BaselineResult(
                baseline_2q_gate_count=float("nan"),
                status=STATUS_BASELINE_ERROR,
                error_msg=str(response.get("error_msg", "subprocess load failed"))[:300],
            )
        return BaselineResult(
            baseline_2q_gate_count=float(response["baseline_2q_gate_count"]),
            status=STATUS_OK,
        )

    def _config_via_worker(
        self,
        worker: _SubprocessWorker,
        configuration: Configuration,
        qasm_out_path: Path | None = None,
    ) -> OptimizationResult:
        """Run one config in the subprocess. Caller guarantees worker is alive."""
        response = worker.run_config(
            configuration.active_qiskit_passes,
            config_id=configuration.config_id,
            qasm_out_path=qasm_out_path,
        )
        if response is None:
            # Timeout (subprocess has been killed by _recv) or protocol EOF.
            timeout_value = float(self.timeout_sec or 0.0)
            return OptimizationResult(
                optimized_2q_gate_count=float("nan"),
                status=STATUS_TIMEOUT,
                error_msg=f"exceeded {self.timeout_sec:.0f}s per-config timeout",
                elapsed_sec=timeout_value,
                optimize_sec=timeout_value,
            )
        if not response.get("ok"):
            return OptimizationResult(
                optimized_2q_gate_count=float("nan"),
                status=str(response.get("status", STATUS_PASS_MANAGER_ERROR)),
                error_msg=str(response.get("error_msg", ""))[:300],
                elapsed_sec=float(response.get("elapsed_sec", 0.0)),
                optimize_sec=float(response.get("optimize_sec", 0.0)),
                translate_sec=float(response.get("translate_sec", 0.0)),
            )
        return OptimizationResult(
            optimized_2q_gate_count=float(response["optimized_2q_gate_count"]),
            status=STATUS_OK,
            elapsed_sec=float(response.get("elapsed_sec", 0.0)),
            optimize_sec=float(response.get("optimize_sec", 0.0)),
            translate_sec=float(response.get("translate_sec", 0.0)),
        )

    def run(self) -> None:
        self._prepare()

        qasm_files = sorted(self.qasm_dir.glob("*.qasm"))
        if self.max_circuits is not None:
            qasm_files = qasm_files[: self.max_circuits]
        if not qasm_files:
            raise FileNotFoundError(
                f"No *.qasm files found in {self.qasm_dir}. Dataset generation has nothing to do."
            )
        logger.info("Found %d QASM circuits in %s", len(qasm_files), self.qasm_dir)

        # We only create a subprocess worker if a timeout is configured.
        worker: _SubprocessWorker | None = None
        if self.timeout_sec is not None:
            worker = _SubprocessWorker(self.target_basis, self.timeout_sec)

        header: list[str] | None = None
        output_file = None
        writer = None
        total_written = 0
        total_skipped_resume = 0
        total_timeouts = 0

        configs_total_estimate = sum(
            1 for qasm_file_path in qasm_files for configuration in self.configurations
            if belongs_to_shard(f"{qasm_file_path.stem}|{configuration.config_id}",
                                self.shard_id, self.num_shards)
        )
        reporter = HeartbeatReporter(
            output_dir=self.output_csv.parent,
            shard_id=self.shard_id,
            num_shards=self.num_shards,
            circuits_total=len(qasm_files),
            configs_total_estimate=configs_total_estimate,
        )
        reporter.start_run()

        try:
            for circuit_idx, qasm_path in enumerate(qasm_files, start=1):
                if self._interrupted:
                    break

                circuit_id = qasm_path.stem
                reporter.start_circuit(circuit_id, circuit_idx)

                # Shard filter: which (circuit, config) pairs belong to us?
                shard_assigned_configurations = [
                    configuration for configuration in self.configurations
                    if belongs_to_shard(
                        f"{circuit_id}|{configuration.config_id}", self.shard_id, self.num_shards,
                    )
                ]
                if not shard_assigned_configurations:
                    reporter.finish_circuit()
                    continue

                # If all configurations assigned to this shard are already in the CSV,
                # we skip loading the heavy QASM file entirely.
                target_circuit_config_pairs = {
                    (circuit_id, configuration.config_id)
                    for configuration in shard_assigned_configurations
                }
                pending_circuit_config_pairs = target_circuit_config_pairs - self.completed_circuit_config_pairs
                if not pending_circuit_config_pairs:
                    total_skipped_resume += len(target_circuit_config_pairs)
                    for _ in range(len(target_circuit_config_pairs)):
                        reporter.skip_config("resume")
                    logger.info(
                        "[%d/%d] %s: all %d shard-owned configs already done, skipping.",
                        circuit_idx, len(qasm_files), circuit_id, len(target_circuit_config_pairs),
                    )
                    reporter.finish_circuit()
                    continue

                # We calculate explanatory variables in the parent process.
                # This prevents recalculating them inside the worker if the worker restarts.
                try:
                    circuit = load_qasm_circuit(str(qasm_path))
                except Exception as exc:
                    logger.error(
                        "[%d/%d] %s: failed to load QASM (%s); skipping circuit.",
                        circuit_idx, len(qasm_files), circuit_id, _short_exc(exc),
                    )
                    reporter.finish_circuit()
                    continue

                try:
                    explanatory_vars = get_explanatory_variables(circuit)
                except Exception as exc:
                    logger.error(
                        "[%d/%d] %s: explanatory-variable calc failed (%s); skipping.",
                        circuit_idx, len(qasm_files), circuit_id, _short_exc(exc),
                    )
                    reporter.finish_circuit()
                    continue

                # Initialize the CSV writer on first success so header
                # matches the first circuit's explanatory-variable keys
                if writer is None:
                    header = self._build_header(list(explanatory_vars.keys()))
                    output_file, writer = self._open_writer(header)

                # Baseline (once per circuit)
                if worker is not None:
                    baseline = self._baseline_via_worker(worker, qasm_path)
                else:
                    baseline = self._measure_baseline(circuit)

                for configuration in shard_assigned_configurations:
                    if self._interrupted:
                        break
                    current_circuit_config_pair = (circuit_id, configuration.config_id)
                    if current_circuit_config_pair in self.completed_circuit_config_pairs:
                        total_skipped_resume += 1
                        reporter.skip_config("resume")
                        continue

                    reporter.start_config(configuration.config_id)

                    qasm_out_path: Path | None = None
                    if self.save_qasm_dir is not None:
                        qasm_out_path = (
                            self.save_qasm_dir
                            / f"{circuit_id}_cfg{configuration.config_id}.qasm"
                        )

                    if baseline.status != STATUS_OK:
                        # If baseline failed, we can't compute a ratio; record
                        # the row and move on. The ML pipeline can filter.
                        result = OptimizationResult(
                            optimized_2q_gate_count=float("nan"),
                            status=baseline.status,
                            error_msg=baseline.error_msg,
                            elapsed_sec=0.0,
                        )
                    elif worker is not None:
                        # A previous timeout might have killed the worker.
                        # We must restart it and reload the circuit before proceeding.
                        if not worker.is_alive():
                            baseline = self._baseline_via_worker(worker, qasm_path)
                            if baseline.status != STATUS_OK:
                                result = OptimizationResult(
                                    optimized_2q_gate_count=float("nan"),
                                    status=baseline.status,
                                    error_msg=baseline.error_msg,
                                    elapsed_sec=0.0,
                                )
                            else:
                                result = self._config_via_worker(
                                    worker, configuration,
                                    qasm_out_path=qasm_out_path,
                                )
                        else:
                            result = self._config_via_worker(
                                worker, configuration,
                                qasm_out_path=qasm_out_path,
                            )
                    else:
                        result = self._measure_configuration(
                            circuit, configuration,
                            qasm_out_path=qasm_out_path,
                        )

                    if result.status == STATUS_TIMEOUT:
                        total_timeouts += 1

                    row = self._build_row(
                        circuit_id=circuit_id,
                        configuration=configuration,
                        explanatory_vars=explanatory_vars,
                        baseline_cx=baseline.baseline_2q_gate_count,
                        optimized_cx=result.optimized_2q_gate_count,
                        status=result.status,
                        error_msg=result.error_msg,
                        elapsed_sec=result.elapsed_sec,
                        optimize_sec=result.optimize_sec,
                        translate_sec=result.translate_sec,
                    )

                    writer.writerow(row)
                    output_file.flush()
                    self.completed_circuit_config_pairs.add(current_circuit_config_pair)
                    total_written += 1
                    reporter.finish_config(result.status, result.elapsed_sec)

                reporter.finish_circuit()

        finally:
            if worker is not None:
                worker.stop(graceful=True)
            if output_file is not None:
                output_file.close()
            stop_status = "interrupted" if self._interrupted else "done"
            reporter.stop(status=stop_status)

        if total_timeouts:
            logger.info(
                "Dataset generation complete. Wrote %d new rows (%d timed out); skipped %d existing. Output: %s",
                total_written, total_timeouts, total_skipped_resume, self.output_csv,
            )
        else:
            logger.info(
                "Dataset generation complete. Wrote %d new rows; skipped %d existing rows. Output: %s",
                total_written, total_skipped_resume, self.output_csv,
            )


def _compute_ratio_and_status(
    baseline_cx: float, optimized_cx: float, status: str,
) -> tuple[float, str]:
    """Calculates the optimization ratio and enforces edge-case semantics.

    Args:
        baseline_cx: Gate count of the baseline circuit.
        optimized_cx: Gate count of the optimized circuit.
        status: Current pipeline status string.

    Returns:
        A tuple of (optimization_ratio, final_status). Handles scenarios like
        circuits starting with zero 2q gates, or configs optimizing all gates away.
    """
    if status != STATUS_OK:
        return float("nan"), status

    if math.isnan(baseline_cx) or math.isnan(optimized_cx):
        return float("nan"), STATUS_PASS_MANAGER_ERROR

    if baseline_cx == 0:
        # Trivial: circuit had no 2q gates to start with. Ratio is defined as 1.0
        return 1.0, STATUS_TRIVIAL_BASELINE

    if optimized_cx == 0:
        # The config eliminated all 2q gates. Infinite ratio record as NaN
        return float("nan"), STATUS_OK

    return baseline_cx / optimized_cx, STATUS_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the training dataset for the ML pipeline."
    )
    parser.add_argument(
        "--qasm-dir", type=Path, required=True,
        help="Directory containing the MQTBench *.qasm circuits.",
    )
    parser.add_argument(
        "--configs", type=Path, required=True,
        help="Path to the compiled YASA CSV (output of generate_samples.py).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Destination CSV (will be appended to if it already exists).",
    )
    parser.add_argument(
        "--max-circuits", type=int, default=None,
        help="Debug knob: only process the first N circuits (alphabetically).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for any sampling library.",
    )
    parser.add_argument(
        "--shard-id", type=int, default=0,
        help=(
            "This worker's shard index (0-based). Use with --num-shards to "
            "split the (circuit, config) workload across multiple machines or "
            "array-job tasks. Each shard writes to its own "
            "'<stem>.part-<shard_id:04d>.csv' file so no cross-worker locking "
            "is needed; merge_shards.py collates them at the end."
        ),
    )
    parser.add_argument(
        "--num-shards", type=int, default=1,
        help=(
            "Total number of shards the workload is split into. With the "
            "default of 1 the output file name is unchanged (back-compat)."
        ),
    )
    parser.add_argument(
        "--timeout", type=float, default=None,
        help=(
            "Per-config wall-clock budget in seconds. When set, each "
            "configuration runs in a subprocess that is SIGKILL'd if it "
            "exceeds the budget; the row is written with status='timeout' "
            "and the next config starts in a fresh subprocess. Required for "
            "unattended cluster runs, since Qiskit's Rust passes ignore "
            "Python signal-based timeouts."
        ),
    )
    parser.add_argument(
        "--save-qasm-dir", type=Path, default=None,
        help="Optional directory to save the optimized and translated OpenQASM circuits.",
    )
    args = parser.parse_args(argv)

    dataset_generator = DatasetGenerator(
        qasm_dir=args.qasm_dir,
        configs_csv=args.configs,
        output_csv=args.output,
        max_circuits=args.max_circuits,
        seed=args.seed,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        timeout_sec=args.timeout,
        save_qasm_dir=args.save_qasm_dir,
    )
    dataset_generator.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())