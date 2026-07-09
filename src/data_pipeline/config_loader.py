"""Configuration loader for dataset generation.

Parses the compiled YASA CSV into configurations. The CustomPassManagerBuilder
uses these configurations to construct Qiskit passes. The CSV contains both concrete pass
features and abstract grouping features. The loader separates these, providing concrete
passes for the builder.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger("config_loader")


@dataclass(frozen=True)
class Configuration:
    """A single parsed and validated YASA configuration.

    Attributes:
        config_id: The unique identifier for the configuration.
        active_qiskit_passes: Concrete passes present in CustomPassManagerBuilder.PASS_MAP.
        full_yasa_feature_state: All columns from the compiled CSV, including abstract parents.
    """

    config_id: int
    active_qiskit_passes: dict[str, bool]       # keys from CustomPassManagerBuilder.PASS_MAP
    full_yasa_feature_state: dict[str, bool]    # every column from the compiled CSV

    def as_ordered_bits(self, ordered_pass_names: Iterable[str]) -> dict[str, bool]:
        """Projects active Qiskit passes onto column order.

        Args:
            ordered_pass_names: An iterable of pass names.

        Returns:
            A dictionary mapping pass names to boolean values in the requested order.
        """
        return {pass_name: self.active_qiskit_passes.get(pass_name, False) for pass_name in ordered_pass_names}


def _parse_cell(raw_cell_string: str) -> bool:
    """Parses a single YASA CSV cell into a boolean.

    Args:
        raw_cell_string: The raw string from the CSV.

    Returns:
        True if '+', False if '-'.

    Raises:
        ValueError: If the cell is corrupt or uncompiled (not '+' or '-').
    """
    stripped_cell_value = raw_cell_string.strip()
    if stripped_cell_value == "+":
        return True
    if stripped_cell_value == "-":
        return False
    raise ValueError(
        f"Unexpected cell value {stripped_cell_value!r} in compiled YASA CSV. "
        "Expected a fully-resolved '+'/'-' cell; ensure the YASA sampler ran "
        "with --completion random (it must not emit '0')."
    )


def load_configurations(csv_path: Path) -> list[Configuration]:
    """Loads configurations from a compiled YASA CSV.

    Args:
        csv_path: Path to the compiled YASA CSV file.

    Returns:
        A list of Configuration objects maintaining the original row order.

    Raises:
        FileNotFoundError: If the CSV file is missing.
        ValueError: If the CSV is empty, malformed, or missing the 'Configuration' column.
    """
    from transpiler.pass_manager_builder import CustomPassManagerBuilder

    supported_qiskit_passes: set[str] = set(CustomPassManagerBuilder.PASS_MAP.keys())

    if not csv_path.exists():
        raise FileNotFoundError(f"Compiled configuration CSV not found: {csv_path}")

    configurations: list[Configuration] = []
    unknown_columns_seen: set[str] = set()

    with csv_path.open("r", newline="") as csv_object:
        reader = csv.DictReader(csv_object, delimiter=";")
        if reader.fieldnames is None:
            raise ValueError(f"Empty or malformed CSV: {csv_path}")

        fieldnames = [field_name.strip() for field_name in reader.fieldnames]
        if "Configuration" not in fieldnames:
            raise ValueError(
                f"Expected a 'Configuration' column in {csv_path}. "
                f"Found columns: {fieldnames}"
            )

        for row_idx, row in enumerate(reader):
            raw_configuration_id = row.get("Configuration", "").strip()
            try:
                config_id = int(raw_configuration_id)
            except ValueError as exc:
                raise ValueError(
                    f"Row {row_idx}: cannot parse Configuration id {raw_configuration_id!r}"
                ) from exc

            full_yasa_feature_state: dict[str, bool] = {}
            active_qiskit_passes: dict[str, bool] = {}

            for column_header, raw_cell_string in row.items():
                column_header = column_header.strip()
                if column_header == "" or column_header == "Configuration":
                    continue
                try:
                    boolean_feature_value = _parse_cell(raw_cell_string if raw_cell_string is not None else "")
                except ValueError as exc:
                    raise ValueError(
                        f"Row {row_idx} ({column_header}): {exc}"
                    ) from exc

                full_yasa_feature_state[column_header] = boolean_feature_value
                if column_header in supported_qiskit_passes:
                    active_qiskit_passes[column_header] = boolean_feature_value
                else:
                    unknown_columns_seen.add(column_header)

            for missing_pass_name in supported_qiskit_passes - active_qiskit_passes.keys():
                active_qiskit_passes[missing_pass_name] = False

            configurations.append(
                Configuration(
                    config_id=config_id,
                    active_qiskit_passes=active_qiskit_passes,
                    full_yasa_feature_state=full_yasa_feature_state,
                )
            )

    abstract_parents_expected = {
        "Qiskit", "OptimizationPasses",
        "Decomposition", "Analysis", "LocalCleanup", "Commutation",
        "Aggregation", "CollectAndCollapse", "GlobalOptimization", "OneQubitOptimization",
    }
    unrecognized_feature_columns = unknown_columns_seen - abstract_parents_expected
    if unrecognized_feature_columns:
        logger.warning(
            "Compiled YASA CSV contains columns neither in PASS_MAP nor in the "
            "known set of abstract parents. Treating them as raw-feature-only. Columns: %s",
            sorted(unrecognized_feature_columns),
        )
    logger.info(
        "Loaded %d configurations from %s "
        "(%d concrete passes per row, %d raw feature columns per row).",
        len(configurations),
        csv_path,
        len(supported_qiskit_passes),
        len(configurations[0].full_yasa_feature_state) if configurations else 0,
    )

    return configurations