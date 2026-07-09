"""Progress reporting for dataset generation.

This module replaces standard progress bars (like tqdm) which fail in our
headless Docker, tmux, and parallel sharding environments.

This ensures that long-running parallel jobs can be safely tracked, even if
the process hangs inside underlying Rust extensions.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any


class HeartbeatReporter:
    """Per-shard progress reporter using stderr heartbeats and atomic JSON state.


    Args:
        output_dir: Base directory where the '.progress' folder will be written.
        shard_id: The unique integer ID for this worker shard.
        num_shards: Total number of active shards.
        circuits_total: Total number of circuits assigned to this shard.
        configs_total_estimate: Estimated total configurations to evaluate.
        cadence_sec: Minimum seconds between heartbeat emissions.
        cadence_configs: Minimum configurations processed before forcing a heartbeat.
    """

    def __init__(
        self,
        *,
        output_dir: Path,
        shard_id: int,
        num_shards: int,
        circuits_total: int,
        configs_total_estimate: int,
        cadence_sec: float = 10.0,
        cadence_configs: int = 20,
    ) -> None:
        self.progress_dir = output_dir / ".progress"
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.progress_dir / f"shard-{shard_id:02d}.json"
        self._tmp_path = self.progress_dir / f"shard-{shard_id:02d}.json.tmp"

        self.shard_id = shard_id
        self.num_shards = num_shards
        self.cadence_sec = float(cadence_sec)
        self.cadence_configs = int(cadence_configs)

        self.circuits_total = int(circuits_total)
        self.configs_total_estimate = int(configs_total_estimate)

        self.circuits_done = 0
        self.configs_done = 0
        self.current_circuit: str | None = None
        self.current_circuit_idx: int = 0
        self.current_config_id: int | None = None
        self._current_config_t0: float | None = None

        self.counts: dict[str, int] = {}
        self.last_cfg_elapsed_sec: float | None = None
        self._total_cfg_elapsed: float = 0.0

        self.status: str = "starting"
        self.error_msg: str | None = None
        self.started_at: float = time.time()
        self.updated_at: float = self.started_at

        self._last_emit_wall: float = 0.0
        self._last_emit_configs: int = 0

    def start_run(self) -> None:
        self.status = "running"
        self._safe_write_json()
        self._safe_emit_line(force=True)

    def start_circuit(self, circuit_id: str, circuit_idx: int) -> None:
        self.current_circuit = circuit_id
        self.current_circuit_idx = circuit_idx
        self._safe_write_json()

    def start_config(self, config_id: int) -> None:
        self.current_config_id = config_id
        self._current_config_t0 = time.perf_counter()
        # Emit before the config starts so a config that stalls inside
        self._safe_emit_maybe()

    def finish_config(self, status: str, elapsed_sec: float) -> None:
        self.configs_done += 1
        self.counts[status] = self.counts.get(status, 0) + 1
        self.last_cfg_elapsed_sec = float(elapsed_sec)
        self._total_cfg_elapsed += float(elapsed_sec)
        self.current_config_id = None
        self._current_config_t0 = None
        self._safe_emit_maybe()

    def skip_config(self, reason: str = "resume") -> None:
        """Record a skipped (already-done) config without counting elapsed time."""
        self.counts[f"skipped_{reason}"] = self.counts.get(f"skipped_{reason}", 0) + 1

    def finish_circuit(self) -> None:
        self.circuits_done += 1
        self.current_circuit = None
        self._safe_write_json()
        self._safe_emit_line(force=True)

    def stop(self, status: str = "done", error_msg: str | None = None) -> None:
        self.status = status
        if error_msg:
            self.error_msg = error_msg
        self._safe_write_json()
        self._safe_emit_line(force=True)

    def _avg_cfg_sec(self) -> float | None:
        if self.configs_done == 0:
            return None
        return self._total_cfg_elapsed / self.configs_done

    def _eta_sec(self) -> float | None:
        avg = self._avg_cfg_sec()
        if avg is None:
            return None
        remaining = max(self.configs_total_estimate - self.configs_done, 0)
        return remaining * avg

    def _current_config_running_sec(self) -> float | None:
        if self._current_config_t0 is None:
            return None
        return time.perf_counter() - self._current_config_t0

    def _safe_emit_maybe(self) -> None:
        now = time.time()
        configs_since = self.configs_done - self._last_emit_configs
        if (now - self._last_emit_wall >= self.cadence_sec
                or configs_since >= self.cadence_configs):
            self._safe_emit_line(force=False)

    def _safe_emit_line(self, force: bool) -> None:
        try:
            self._emit_line()
            self._write_json()
        except Exception:
            pass

    def _safe_write_json(self) -> None:
        try:
            self._write_json()
        except Exception:
            pass

    def _emit_line(self) -> None:
        now = time.time()
        self._last_emit_wall = now
        self._last_emit_configs = self.configs_done

        ok = self.counts.get("ok", 0)
        to = self.counts.get("timeout", 0)
        err = (self.counts.get("pm_error", 0)
               + self.counts.get("translation_error", 0)
               + self.counts.get("baseline_error", 0))
        triv = self.counts.get("trivial_baseline", 0)

        avg = self._avg_cfg_sec()
        eta = self._eta_sec()
        running_now = self._current_config_running_sec()

        parts: list[str] = [
            f"[shard {self.shard_id:02d}]",
            time.strftime("%H:%M:%S", time.localtime(now)),
        ]
        if self.current_circuit:
            parts.append(
                f"circuit {self.current_circuit_idx}/{self.circuits_total}"
                f" ({self.current_circuit})"
            )
        else:
            parts.append(f"circuits {self.circuits_done}/{self.circuits_total}")

        parts.append(
            f"cfg {self.configs_done}/{self.configs_total_estimate}"
        )
        parts.append(f"| ok={ok} to={to} err={err} triv={triv}")
        if avg is not None:
            parts.append(f"| {avg:.2f}s/cfg")
        if running_now is not None and self.current_config_id is not None:
            parts.append(
                f"| on cfg {self.current_config_id} for {running_now:.0f}s"
            )
        if eta is not None:
            parts.append(f"| ETA {_fmt_duration(eta)}")
        if self.status not in ("running", "starting"):
            parts.append(f"| status={self.status}")

        line = " ".join(parts)
        print(line, file=sys.stderr, flush=True)

    def _write_json(self) -> None:
        self.updated_at = time.time()
        state: dict[str, Any] = {
            "shard_id": self.shard_id,
            "num_shards": self.num_shards,
            "pid": os.getpid(),
            "status": self.status,
            "circuits_done": self.circuits_done,
            "circuits_total": self.circuits_total,
            "current_circuit": self.current_circuit,
            "current_circuit_idx": self.current_circuit_idx,
            "current_config_id": self.current_config_id,
            "current_config_running_sec": self._current_config_running_sec(),
            "configs_done": self.configs_done,
            "configs_total_estimate": self.configs_total_estimate,
            "counts": dict(self.counts),
            "last_cfg_elapsed_sec": self.last_cfg_elapsed_sec,
            "avg_cfg_elapsed_sec": self._avg_cfg_sec(),
            "eta_sec": self._eta_sec(),
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "cadence_sec": self.cadence_sec,
        }
        if self.error_msg:
            state["error_msg"] = self.error_msg

        # Atomic rewrite so a concurrent reader never sees half a file.
        with self._tmp_path.open("w") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self._tmp_path, self.json_path)


def _fmt_duration(sec: float) -> str:
    sec = max(float(sec), 0.0)
    if sec < 60:
        return f"{sec:.0f}s"
    if sec < 3600:
        return f"{int(sec // 60)}m{int(sec % 60):02d}s"
    if sec < 86400:
        return f"{int(sec // 3600)}h{int((sec % 3600) // 60):02d}m"
    return f"{int(sec // 86400)}d{int((sec % 86400) // 3600):02d}h"
