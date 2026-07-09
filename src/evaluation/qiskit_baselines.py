"""Computes baseline 2-qubit gate counts using Qiskit's preset init stage.

This script evaluates circuits at optimization levels 0, 1, 2, and 3 by running
Qiskit's hardware-agnostic preset init stage (no target/basis/coupling,
routing_method="none", approximation_degree=1.0) and then collapsing to basis S
with the shared translation PassManager, exactly how the custom-configuration
dataset is measured, so the baselines are directly comparable. It shares
operational conventions with the main dataset generator, including deterministic
sharding, crash resumability, progress heartbeats, and wall-clock
timeout enforcement via a subprocess worker.

status is 'ok' | 'error' | 'timeout'. On non-ok status the four baseline_cx
columns (and baseline_time columns) are NaN and error_msg has a short
exception summary or the timeout annotation.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from data_pipeline.baseline import (
    TARGET_BASIS,
    build_translation_pass_manager,
    init_stage_two_qubit_counts,
)
from data_pipeline.explanatory_variables_calculator import load_qasm_circuit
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

logger = logging.getLogger("qiskit_baselines")

LEVELS: tuple[int, ...] = (0, 1, 2, 3)

STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"


def _baseline_resume_key(row: dict[str, str]) -> str | None:
    """Resume key for the baselines CSV: the circuit_id (one row per circuit)."""
    circuit_id = (row.get("circuit_id") or "").strip()
    return circuit_id or None


@dataclass
class BaselineRow:
    circuit_id: str
    counts: dict[int, float]    # level -> 2q count (NaN on non-ok status)
    status: str
    times: dict[int, float] = field(default_factory=dict)  # level -> init+translate seconds
    error_msg: str = ""
    elapsed_sec: float = 0.0


class _SubprocessBaselineWorker(SubprocessWorker):
    """Runs baseline transpilation inside a long-lived evaluation.run_one_baseline
    subprocess, so the parent can enforce a strict per-circuit wall-clock timeout
    via SIGKILL.
    """

    def __init__(self, basis_gates: tuple[str, ...],
                 per_circuit_timeout: float, seed: int) -> None:
        super().__init__("evaluation.run_one_baseline", reader_name="run_one_baseline-reader")
        self.basis_gates = tuple(basis_gates)
        self.per_circuit_timeout = float(per_circuit_timeout)
        self.seed = int(seed)

    def run_circuit(self, qasm_path: Path) -> dict | None:
        msg = {
            "cmd": "run",
            "qasm_path": str(qasm_path),
            "basis_gates": list(self.basis_gates),
            "levels": list(LEVELS),
            "seed": self.seed,
        }
        if not self._send(msg):
            return None
        return self._recv(self.per_circuit_timeout)


class QiskitBaselineGenerator:
    """Orchestrates the generation of Qiskit baseline counts.

    Evaluates circuits across Qiskit optimization levels 0 through 3,
    handling sharding, resumability, timeouts, and metric tracking.

    Args:
        qasm_dir: Directory containing the QASM circuits.
        output_csv: Path to save the baseline results.
        basis_gates: Iterable of valid hardware basis gates.
        max_circuits: Optional limit on the number of circuits to process.
        seed: Random seed for the transpiler.
        shard_id: The ID of this worker shard.
        num_shards: Total number of worker shards.
        timeout_sec: Maximum wall-clock time allowed per circuit.
        qasm_iter: Optional explicit iterable of QASM paths.
    """

    def __init__(
        self,
        qasm_dir: Path,
        output_csv: Path,
        *,
        basis_gates: Iterable[str] = TARGET_BASIS,
        max_circuits: int | None = None,
        seed: int = 42,
        shard_id: int = 0,
        num_shards: int = 1,
        timeout_sec: float | None = None,
        qasm_iter: Iterable[Path] | None = None,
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
        self.qasm_iter = qasm_iter
        self.output_csv = shard_output_path(output_csv, shard_id, num_shards)
        self.basis_gates = tuple(basis_gates)
        # Shared translation PM (collapse to basis S) for the in-process baseline path.
        self._translation_pass_manager = build_translation_pass_manager(self.basis_gates)
        self.max_circuits = max_circuits
        self.seed = int(seed)
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.timeout_sec = timeout_sec

        self.already_done: set[str] = set()
        self._header_written: bool = False
        self._interrupted: bool = False

    def _prepare(self) -> None:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        if self.num_shards > 1:
            logger.info(
                "Shard %d/%d - writing to %s",
                self.shard_id, self.num_shards, self.output_csv,
            )
        if self.timeout_sec is not None:
            logger.info(
                "Per-circuit timeout: %.1fs (circuits run in a subprocess; "
                "killed and marked 'timeout' if exceeded).",
                self.timeout_sec,
            )

        if self.output_csv.exists() and self.output_csv.stat().st_size > 0:
            repair_torn_last_row(self.output_csv)
            self._header_written = True
            self.already_done = load_completed_keys(self.output_csv, _baseline_resume_key)
            logger.info(
                "Resume: %d circuits already present in %s",
                len(self.already_done), self.output_csv,
            )
        else:
            self._header_written = False
            self.already_done = set()

        def _handler(signum, _frame):  # noqa: ANN001
            logger.warning("Caught signal %s; finishing current row then exiting.", signum)
            self._interrupted = True
        signal.signal(signal.SIGINT, _handler)
        try:
            signal.signal(signal.SIGTERM, _handler)
        except (AttributeError, ValueError):
            pass

    @staticmethod
    def _header() -> list[str]:
        return [
            "circuit_id",
            *[f"baseline_cx_O{lv}" for lv in LEVELS],
            *[f"baseline_time_O{lv}" for lv in LEVELS],
            "status",
            "error_msg",
            "elapsed_sec",
        ]

    @staticmethod
    def _row_as_dict(row: BaselineRow) -> dict[str, object]:
        out: dict[str, object] = {"circuit_id": row.circuit_id}
        for lv in LEVELS:
            out[f"baseline_cx_O{lv}"] = row.counts.get(lv, float("nan"))
        for lv in LEVELS:
            out[f"baseline_time_O{lv}"] = round(row.times.get(lv, float("nan")), 4)
        out["status"] = row.status
        out["error_msg"] = row.error_msg
        out["elapsed_sec"] = round(row.elapsed_sec, 4)
        return out

    def _open_writer(self, header: list[str]):
        f, writer = open_appendable_csv_writer(
            self.output_csv, header, header_already_written=self._header_written,
        )
        self._header_written = True
        return f, writer

    def _compute_in_process(self, qasm_path: Path) -> BaselineRow:
        """Runs the hardware-agnostic init-stage baselines for a circuit in this process.

        For each optimization level we run Qiskit's preset init stage (no target/basis),
        collapse to basis S with the shared translation PM, and count 2q gates.

        Args:
            qasm_path: Path to the circuit file.

        Returns:
            A BaselineRow containing the per-level gate counts + times, or error status.
        """
        circuit_id = qasm_path.stem
        t0 = time.perf_counter()
        try:
            qc = load_qasm_circuit(str(qasm_path))
        except Exception as exc:
            return BaselineRow(
                circuit_id=circuit_id,
                counts={lv: float("nan") for lv in LEVELS},
                times={lv: float("nan") for lv in LEVELS},
                status=STATUS_ERROR,
                error_msg=f"load: {_short_exc(exc)}",
                elapsed_sec=time.perf_counter() - t0,
            )

        try:
            counts, times = init_stage_two_qubit_counts(
                qc, LEVELS,
                translation_pass_manager=self._translation_pass_manager,
                approximation_degree=1.0, seed=self.seed,
            )
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            return BaselineRow(
                circuit_id=circuit_id,
                counts={lv: float("nan") for lv in LEVELS},
                times={lv: float("nan") for lv in LEVELS},
                status=STATUS_ERROR,
                error_msg=_short_exc(exc),
                elapsed_sec=time.perf_counter() - t0,
            )
        return BaselineRow(
            circuit_id=circuit_id,
            counts=counts,
            times=times,
            status=STATUS_OK,
            elapsed_sec=time.perf_counter() - t0,
        )

    def _compute_via_worker(
        self, worker: _SubprocessBaselineWorker, qasm_path: Path,
    ) -> BaselineRow:
        circuit_id = qasm_path.stem
        try:
            worker.ensure_alive()
        except Exception as exc:
            return BaselineRow(
                circuit_id=circuit_id,
                counts={lv: float("nan") for lv in LEVELS},
                status=STATUS_ERROR,
                error_msg=f"worker spawn: {_short_exc(exc)}",
            )

        response = worker.run_circuit(qasm_path)
        if response is None:
            return BaselineRow(
                circuit_id=circuit_id,
                counts={lv: float("nan") for lv in LEVELS},
                status=STATUS_TIMEOUT,
                error_msg=f"exceeded {self.timeout_sec:.0f}s per-circuit timeout",
                elapsed_sec=float(self.timeout_sec or 0.0),
            )
        if not response.get("ok"):
            return BaselineRow(
                circuit_id=circuit_id,
                counts={lv: float("nan") for lv in LEVELS},
                status=str(response.get("status", STATUS_ERROR)),
                error_msg=str(response.get("error_msg", ""))[:300],
                elapsed_sec=float(response.get("elapsed_sec", 0.0)),
            )

        counts_raw = response.get("counts", {})
        times_raw = response.get("times", {})
        counts: dict[int, float] = {}
        times: dict[int, float] = {}
        for lv in LEVELS:
            try:
                counts[lv] = float(counts_raw[str(lv)])
            except (KeyError, TypeError, ValueError):
                counts[lv] = float("nan")
            try:
                times[lv] = float(times_raw[str(lv)])
            except (KeyError, TypeError, ValueError):
                times[lv] = float("nan")
        return BaselineRow(
            circuit_id=circuit_id,
            counts=counts,
            times=times,
            status=STATUS_OK,
            elapsed_sec=float(response.get("elapsed_sec", 0.0)),
        )

    def run(self) -> Path:
        self._prepare()

        if self.qasm_iter is not None:
            qasm_paths = sorted(self.qasm_iter)
        else:
            if not self.qasm_dir.exists():
                raise FileNotFoundError(f"QASM directory not found: {self.qasm_dir}")
            qasm_paths = sorted(self.qasm_dir.glob("*.qasm"))

        if self.max_circuits is not None:
            qasm_paths = qasm_paths[: self.max_circuits]
        if not qasm_paths:
            raise FileNotFoundError(
                f"No *.qasm files found in {self.qasm_dir}. Nothing to do."
            )

        worker: _SubprocessBaselineWorker | None = None
        if self.timeout_sec is not None:
            worker = _SubprocessBaselineWorker(
                self.basis_gates, self.timeout_sec, self.seed,
            )

        circuits_this_shard = sum(
            1 for qp in qasm_paths
            if belongs_to_shard(qp.stem, self.shard_id, self.num_shards)
        )
        reporter = HeartbeatReporter(
            output_dir=self.output_csv.parent,
            shard_id=self.shard_id,
            num_shards=self.num_shards,
            circuits_total=circuits_this_shard,
            configs_total_estimate=circuits_this_shard,
        )
        reporter.start_run()

        header = self._header()
        out_file = None
        writer = None
        total_written = 0
        total_skipped_resume = 0
        total_timeouts = 0

        try:
            for idx, qp in enumerate(qasm_paths, start=1):
                if self._interrupted:
                    break
                cid = qp.stem
                if not belongs_to_shard(cid, self.shard_id, self.num_shards):
                    continue
                reporter.start_circuit(cid, idx)

                if cid in self.already_done:
                    total_skipped_resume += 1
                    reporter.skip_config("resume")
                    reporter.finish_circuit()
                    continue

                if writer is None:
                    out_file, writer = self._open_writer(header)

                reporter.start_config(0)
                if worker is not None:
                    row = self._compute_via_worker(worker, qp)
                else:
                    row = self._compute_in_process(qp)

                writer.writerow(self._row_as_dict(row))
                out_file.flush()
                self.already_done.add(cid)
                total_written += 1
                if row.status == STATUS_TIMEOUT:
                    total_timeouts += 1
                reporter.finish_config(row.status, row.elapsed_sec)
                reporter.finish_circuit()

                if row.status == STATUS_OK:
                    logger.info(
                        "  [%d/%d] %s: O0=%.0f O1=%.0f O2=%.0f O3=%.0f (%.2fs)",
                        idx, len(qasm_paths), cid,
                        row.counts[0], row.counts[1], row.counts[2], row.counts[3],
                        row.elapsed_sec,
                    )
                else:
                    logger.warning(
                        "  [%d/%d] %s: %s (%s)",
                        idx, len(qasm_paths), cid, row.status, row.error_msg,
                    )

        finally:
            if worker is not None:
                worker.stop(graceful=True)
            if out_file is not None:
                out_file.close()
            stop_status = "interrupted" if self._interrupted else "done"
            reporter.stop(status=stop_status)

        if total_timeouts:
            logger.info(
                "Qiskit baselines done. Wrote %d new rows (%d timed out); "
                "skipped %d existing. Output: %s",
                total_written, total_timeouts, total_skipped_resume, self.output_csv,
            )
        else:
            logger.info(
                "Qiskit baselines done. Wrote %d new rows; skipped %d existing. Output: %s",
                total_written, total_skipped_resume, self.output_csv,
            )
        return self.output_csv


def compute_qiskit_baselines(
    qasm_dir: Path,
    output_csv: Path,
    *,
    max_circuits: int | None = None,
    seed: int = 42,
    qasm_iter: Iterable[Path] | None = None,
    shard_id: int = 0,
    num_shards: int = 1,
    timeout_sec: float | None = None,
) -> Path:
    """Convenience wrapper to instantiate and run the QiskitBaselineGenerator.

    Args:
        qasm_dir: Directory containing the QASM circuits.
        output_csv: Path to save the baseline results.
        max_circuits: Optional limit on the number of circuits to process.
        seed: Random seed for the transpiler.
        qasm_iter: Optional explicit iterable of QASM paths.
        shard_id: The ID of this worker shard.
        num_shards: Total number of worker shards.
        timeout_sec: Maximum wall-clock time allowed per circuit.

    Returns:
        The path to the generated CSV file.
    """
    gen = QiskitBaselineGenerator(
        qasm_dir=qasm_dir,
        output_csv=output_csv,
        max_circuits=max_circuits,
        seed=seed,
        shard_id=shard_id,
        num_shards=num_shards,
        timeout_sec=timeout_sec,
        qasm_iter=qasm_iter,
    )
    return gen.run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qasm-dir", type=Path, required=True,
                        help="Directory containing *.qasm files.")
    parser.add_argument("--output", type=Path,
                        default=Path("results/tables/qiskit_baselines.csv"),
                        help="Destination CSV (append if exists).")
    parser.add_argument("--max-circuits", type=int, default=None,
                        help="Debug knob: only process the first N circuits alphabetically.")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed_transpiler passed to Qiskit's transpile().")
    parser.add_argument(
        "--shard-id", type=int, default=0,
        help=(
            "This worker's shard index (0-based). Use with --num-shards to "
            "split circuits across multiple machines or array-job tasks. Each "
            "shard writes to its own '<stem>.part-<shard_id:04d>.csv' file; "
            "merge_shards.py collates them at the end."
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
            "Per-circuit wall-clock budget in seconds. When set, each circuit "
            "is transpiled in a subprocess that is SIGKILL'd if it exceeds the "
            "budget; the row is written with status='timeout' and the next "
            "circuit starts in a fresh subprocess. Required for unattended "
            "cluster runs, since Qiskit's Rust passes ignore Python "
            "signal-based timeouts."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("qiskit").setLevel(logging.WARNING)

    gen = QiskitBaselineGenerator(
        qasm_dir=args.qasm_dir,
        output_csv=args.output,
        max_circuits=args.max_circuits,
        seed=args.seed,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        timeout_sec=args.timeout,
    )
    gen.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
