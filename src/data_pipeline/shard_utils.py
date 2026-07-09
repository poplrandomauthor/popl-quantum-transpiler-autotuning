"""Shared sharding, resume, and subprocess-worker handling.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from typing import Any, Callable, Hashable

logger = logging.getLogger("shard_utils")


def shard_output_path(base: Path, shard_id: int, num_shards: int) -> Path:
    """Derives the per-shard output file path.

    Returns the original path when running a single shard; otherwise appends the
    shard id to the stem (e.g. file.part-0001.csv) so shards never contend on
    one file and merge_shards can collate them.
    """
    if num_shards <= 1:
        return base
    return base.parent / f"{base.stem}.part-{shard_id:04d}{base.suffix}"


def belongs_to_shard(key: str, shard_id: int, num_shards: int) -> bool:
    if num_shards <= 1:
        return True
    return (zlib.crc32(key.encode("utf-8")) % num_shards) == shard_id


def repair_torn_last_row(path: Path) -> None:
    """Truncates an incomplete final row left by a hard crash mid-write.

    File flushing is not atomic. If the process was killed mid-write the file
    lacks a trailing newline; this rewinds to the last complete newline so CSV
    parsers don't choke and the completed rows are preserved. The dropped item is
    re-processed naturally on resume.
    """
    size = path.stat().st_size
    if size == 0:
        return
    with path.open("rb+") as binary_file:
        binary_file.seek(size - 1)
        if binary_file.read(1) == b"\n":
            return  # File ends cleanly.

        # Scan backwards in chunks for the last newline.
        chunk_size = 4096
        pos = size
        while pos > 0:
            read_size = min(chunk_size, pos)
            pos -= read_size
            binary_file.seek(pos)
            chunk = binary_file.read(read_size)
            newline_byte_index = chunk.rfind(b"\n")
            if newline_byte_index != -1:
                truncate_at = pos + newline_byte_index + 1
                binary_file.truncate(truncate_at)
                logger.warning(
                    "Repaired torn final row in %s (dropped %d trailing bytes).",
                    path, size - truncate_at,
                )
                return
        # No newline found anywhere. The entire file is just one broken row.
        binary_file.truncate(0)
        logger.warning("Output file %s had no complete rows; truncated to 0 bytes.", path)


def load_completed_keys(
    path: Path, key_fn: Callable[[dict[str, str]], Hashable | None],
) -> set:
    """Scans an existing output CSV and returns the set of already-completed keys.

    key_fn maps a parsed CSV row (a dict) to a hashable resume key, or
    None to skip a malformed/irrelevant row.
    """
    done: set = set()
    with path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            return done
        for row in reader:
            key = key_fn(row)
            if key is not None:
                done.add(key)
    return done


def open_appendable_csv_writer(
    path: Path, header: list[str], *, header_already_written: bool,
) -> tuple[Any, "csv.DictWriter"]:
    """Opens the output CSV for resumable writing.
    """
    mode = "a" if header_already_written else "w"
    output_file = path.open(mode, newline="")
    writer = csv.DictWriter(output_file, fieldnames=header)
    if not header_already_written:
        writer.writeheader()
    return output_file, writer


def short_exc(exc: BaseException, *, limit: int = 300) -> str:
    """Formats an exception into a single-line string safe for CSV storage."""
    text = f"{type(exc).__name__}: {exc}"
    text = text.replace("\n", " ").replace("\r", " ").replace('"', "'")
    return text[:limit]


def is_fatal(exc: BaseException) -> bool:
    """Identifies exceptions that must immediately halt the pipeline.

    KeyboardInterrupt and SystemExit must propagate.
    """
    return isinstance(exc, (KeyboardInterrupt, SystemExit))


class SubprocessWorker:
    """Long-lived subprocess driven over a line-based JSON protocol.

    Qiskit's compiled Rust passes ignore Python signals, so thread timeouts and
    signal.alarm cannot stop a hanging pass. Running the work in a subprocess
    lets the parent enforce a wall-clock timeout via SIGKILL. The worker
    runs in a new session (start_new_session=True) so a SIGINT on the parent
    terminal does not kill it before the parent handles shutdown.

    Subclasses add the command-specific request methods, building their own
    messages and calling :meth:`_send` / :meth:`_recv`.
    """

    STOP_GRACE_SEC = 5.0

    def __init__(self, module: str, *, reader_name: str = "worker-reader") -> None:
        self._module = module
        self._reader_name = reader_name
        self.proc: subprocess.Popen | None = None
        self._queue: queue.Queue | None = None
        self._reader_thread: threading.Thread | None = None

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        env = os.environ.copy()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", self._module],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Inheriting the parent's stderr ensures worker-side tracebacks print
            # to the console without the parent having to drain a pipe.
            text=True,
            bufsize=1,  # line-buffered; safe because each write ends in '\n'
            start_new_session=True,
            env=env,
        )
        self._queue = queue.Queue()
        self._reader_thread = threading.Thread(
            target=self._reader_loop, name=self._reader_name, daemon=True,
        )
        self._reader_thread.start()

    def ensure_alive(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._hard_stop()
            self.start()

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, graceful: bool = True) -> None:
        if self.proc is None:
            return
        if graceful and self.is_alive():
            self._send({"cmd": "exit"})
            try:
                self.proc.wait(timeout=self.STOP_GRACE_SEC)
            except subprocess.TimeoutExpired:
                pass
        self._hard_stop()

    def _hard_stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=self.STOP_GRACE_SEC)
            except subprocess.TimeoutExpired:
                logger.warning("Subprocess did not exit after SIGKILL; leaking it.")
        self.proc = None
        self._queue = None
        self._reader_thread = None

    def _reader_loop(self) -> None:
        assert self.proc is not None and self._queue is not None
        try:
            for line in self.proc.stdout:  # type: ignore[union-attr]
                self._queue.put(line)
        except Exception as exc:  # noqa: BLE001
            logger.debug("reader thread exiting on %r", exc)
        finally:
            if self._queue is not None:
                self._queue.put(None)  # EOF sentinel

    def _send(self, msg: dict) -> bool:
        if self.proc is None or self.proc.stdin is None:
            return False
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def _recv(self, timeout: float) -> dict | None:
        """Waits for a JSON response from the worker up to timeout seconds.

        Returns the parsed dict, or None on timeout or EOF (worker died). On
        timeout the subprocess is immediately killed to prevent protocol desync.
        """
        if self._queue is None:
            return None
        try:
            line = self._queue.get(timeout=timeout)
        except queue.Empty:
            logger.warning("Subprocess exceeded %.1fs; killing it.", timeout)
            self._hard_stop()
            return None
        if line is None:
            return None  # EOF — subprocess died
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Subprocess sent non-JSON line: %r", line[:200])
            return None
