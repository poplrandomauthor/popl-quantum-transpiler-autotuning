"""Merges per-shard dataset CSVs into a single output file.

When generating datasets in parallel, each worker writes to its own shard
file. This script safely concatenates these shards into one final CSV. It
validates that all shards share the exact same schema and deduplicates any
overlapping rows.

The merge operation is atomic. It writes to a temporary file first and
replaces the target destination only upon success. This prevents leaving
a half-written file if the process is interrupted.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from glob import glob
from pathlib import Path

logger = logging.getLogger("merge_shards")


def merge_shards(pattern: str, output: Path) -> tuple[int, int]:
    """Concatenates all CSV files matching a glob pattern into a single file.

    Args:
        pattern: A shell glob pattern matching the shard CSV files.
        output: The destination path for the merged CSV.

    Returns:
        A tuple containing the number of shards merged and the total rows written.

    Raises:
        FileNotFoundError: If the provided pattern matches no files.
        ValueError: If any shard has a different column schema than the first.
    """
    shard_paths = sorted(Path(p) for p in glob(pattern))
    shard_paths = [matched_file_path for matched_file_path in shard_paths if matched_file_path.resolve() != output.resolve()]
    if not shard_paths:
        raise FileNotFoundError(f"No shard files matched pattern: {pattern}")

    output.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first to guarantee atomic replacement later.
    tmp_path = output.with_suffix(output.suffix + ".tmp")

    expected_csv_column_headers: list[str] | None = None
    total_merged_rows_count = 0
    processed_circuit_config_pairs: set[tuple[str, str]] = set()
    duplicates = 0

    with tmp_path.open("w", newline="") as out_f:
        writer: csv.DictWriter | None = None

        for shard in shard_paths:
            with shard.open("r", newline="") as in_f:
                reader = csv.DictReader(in_f)
                if reader.fieldnames is None:
                    logger.warning("Shard %s is empty; skipping.", shard)
                    continue

                if expected_csv_column_headers is None:
                    expected_csv_column_headers = list(reader.fieldnames)
                    writer = csv.DictWriter(out_f, fieldnames=expected_csv_column_headers)
                    writer.writeheader()
                elif list(reader.fieldnames) != expected_csv_column_headers:
                    raise ValueError(
                        f"Schema mismatch in {shard}.\n"
                        f"  expected: {expected_csv_column_headers}\n"
                        f"  got:      {list(reader.fieldnames)}\n"
                        "Shards produced with different explanatory-variable "
                        "sets cannot be merged; re-run the mismatching shards."
                    )

                shard_rows = 0
                for row in reader:
                    circuit_config_unique_key = (row.get("circuit_id", ""), row.get("config_id", ""))
                    if circuit_config_unique_key in processed_circuit_config_pairs:
                        duplicates += 1
                        continue
                    processed_circuit_config_pairs.add(circuit_config_unique_key)
                    writer.writerow(row)
                    total_merged_rows_count += 1
                    shard_rows += 1
                logger.info("  %s: %d rows", shard.name, shard_rows)

    os.replace(tmp_path, output)

    if duplicates:
        logger.warning(
            "Found %d duplicate (circuit_id, config_id) pairs across shards; "
            "kept the first occurrence of each. This indicates a sharding "
            "mismatch — did you run shards with different --num-shards values?",
            duplicates,
        )

    return len(shard_paths), total_merged_rows_count


def main(argv: list[str] | None = None) -> int:
    """Parses CLI arguments and executes the shard merging process."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern", required=True,
        help="Glob pattern for the shard CSVs (quote it to avoid shell expansion).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Destination CSV. Written atomically via rename.",
    )
    args = parser.parse_args(argv)

    shards, rows = merge_shards(args.pattern, args.output)
    logger.info("Merged %d shards -> %s (%d rows).", shards, args.output, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
