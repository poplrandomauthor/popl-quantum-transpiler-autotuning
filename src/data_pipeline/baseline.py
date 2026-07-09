"""
Baseline utilities for dataset generation.
This module defines the canonical target basis and provides the standard
translation pipeline. These tools ensure that both baseline and optimized
circuits are evaluated fairly against the same basis before
we measure their 2-qubit gate counts.

Provides:
  - TARGET_BASIS: the target basis set S = {Rz, SX, X, CX} + non-gate ops.
  - build_translation_pass_manager: builds the fixed post-optimization translation/synthesis
    PassManager used both to compute the baseline and to collapse optimized circuits into S.
  - count_two_qubit_gates: counts 2q gates on a circuit.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Iterable

from qiskit.transpiler.optimization_metric import OptimizationMetric
from qiskit import QuantumCircuit
from qiskit.circuit.equivalence_library import (
    SessionEquivalenceLibrary as _SEL,
)
from qiskit.passmanager import ConditionalController
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (
    BasisTranslator,
    GatesInBasis,
    HighLevelSynthesis,
    UnitarySynthesis,
)

logger = logging.getLogger("baseline")

# Target basis set S = {Rz, SX, X, CX}
# We must include non-gate operations (measure, reset, barrier, delay) here.
# If we omit them, Qiskit's BasisTranslator will throw an error in some qiskit version, because it tires to translate,
# for instance, barrier into S.
TARGET_BASIS: tuple[str, ...] = (
    "rz", "sx", "x", "cx",
    "id",
    "measure", "reset", "barrier", "delay",
)


def build_translation_pass_manager(target_basis: Iterable[str] = TARGET_BASIS) -> PassManager:
    """
    Builds the fixed post-optimization translation PassManager.

    This manager synthesizes high-level objects and translates all remaining
    gates into the canonical target basis. It is applied to both baseline
    and optimized circuits to ensure an apples-to-apples comparison.

    Order (matches Qiskit preset common.py: synthesis first, then basis translation):
      1. HighLevelSynthesis   - collapses Clifford / LinearFunction / abstract objects
      2. UnitarySynthesis     - synthesizes UnitaryGate objects using the target basis
      3. BasisTranslator      - translates remaining gates into target_basis

    The three synthesis/translation tasks are wrapped behind a GatesInBasis check:
    if the circuit is already expressed purely in target_basis, the whole block is
    skipped. Translating an in-basis circuit is a no-op for the 2q-gate count, so the
    result is identical while avoiding the (expensive) synthesis passes. This matters
    now that we record per-configuration execution time.

    We use exact synthesis (approximation_degree=1.0 means NO approximation per
    Qiskit docs).

    Args:
        target_basis: An iterable of allowed target hardware operations. Defaults to TARGET_BASIS.

    Returns:
        A Qiskit PassManager configured for exact synthesis and basis translation.
    """
    target_basis_list = list(target_basis)
    translation_tasks = [
        HighLevelSynthesis(optimization_metric=OptimizationMetric.COUNT_2Q),
        UnitarySynthesis(basis_gates=target_basis_list, approximation_degree=1.0),
        BasisTranslator(_SEL, target_basis=target_basis_list),
    ]

    # GatesInBasis sets property_set["all_gates_in_basis"]; the ConditionalController
    # runs the translation tasks only when something still needs translating.
    def _needs_translation(property_set) -> bool:
        return not property_set["all_gates_in_basis"]

    translation_pass_manager = PassManager()
    translation_pass_manager.append(GatesInBasis(basis_gates=target_basis_list))
    translation_pass_manager.append(
        ConditionalController(translation_tasks, condition=_needs_translation)
    )
    return translation_pass_manager


def count_two_qubit_gates(circuit: QuantumCircuit) -> int:
    """Counts the number of 2-qubit gates in a circuit.

    This explicitly ignores directives (like barriers) and non-gate operations
    (like measures). After translation, this should practically just be the CX
    gate count. We keep the logic generic.

    Args:
        circuit: The quantum circuit to analyze.

    Returns:
        The total count of valid 2-qubit gates.
    """
    non_gate_operations_to_be_skipped = {"barrier", "snapshot", "measure", "reset", "delay"}
    two_qubit_gate_count = 0
    for circuit_instruction in circuit.data:
        if circuit_instruction.operation.name in non_gate_operations_to_be_skipped:
            continue
        if len(circuit_instruction.qubits) == 2:
            two_qubit_gate_count += 1
    return two_qubit_gate_count


def assert_circuit_in_basis(circuit: QuantumCircuit, basis: Iterable[str]) -> None:
    allowed_basis_operations = set(basis)
    invalid_gate_names: set[str] = set()
    for circuit_instruction in circuit.data:
        operation_name = circuit_instruction.operation.name
        if operation_name not in allowed_basis_operations:
            invalid_gate_names.add(operation_name)
    if invalid_gate_names:
        raise AssertionError(
            f"Circuit contains gates not in target basis {sorted(allowed_basis_operations)}: "
            f"{sorted(invalid_gate_names)}"
        )


@lru_cache(maxsize=None)
def _cached_init_stage_pass_manager(optimization_level: int, approximation_degree: float, seed: int):
    """Builds and caches Qiskit's preset *init* stage, run hardware-agnostically.

    No target / basis_gates / coupling_map are supplied, so optimization happens on
    the compact intermediate representation — exactly mirroring our custom method,
    which also defers basis translation. routing_method="none" keeps the init from
    inserting ElidePermutations (and from swap-splitting), since we have no
    routing/layout stage to reconcile a permutation.

    The returned StagePassManager is reusable across circuits (PassManager.run
    resets its property set per call). It may be None at optimization_level 0,
    where the preset init stage is empty without a coupling map.
    """
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    preset_pass_manager = generate_preset_pass_manager(
        optimization_level=int(optimization_level),
        basis_gates=None,
        coupling_map=None,
        target=None,
        routing_method="none",
        approximation_degree=approximation_degree,
        seed_transpiler=seed,
    )
    return preset_pass_manager.init


def init_stage_two_qubit_counts(
    circuit: QuantumCircuit,
    levels: Iterable[int],
    *,
    translation_pass_manager: PassManager,
    approximation_degree: float = 1.0,
    seed: int = 42,
) -> tuple[dict[int, float], dict[int, float]]:
    """Runs Qiskit's hardware-agnostic init stage per optimization level and counts 2q gates.

    For each level we run the (cached) preset init stage, then collapse the result
    into the target basis with the shared translation PassManager, then count 2q gates.
    This mirrors exactly how the custom-configuration dataset is measured, so the
    Qiskit O0..O3 baselines are directly comparable.

    Args:
        circuit: The circuit to evaluate.
        levels: Optimization levels to run (typically 0..3).
        translation_pass_manager: The shared translation PM (collapse to basis S).
        approximation_degree: 1.0 means exact synthesis (no approximation).
        seed: seed_transpiler for deterministic init-stage passes.

    Returns:
        (counts_by_level, seconds_by_level) keyed by integer optimization level.
        seconds_by_level times the full init + translation work for that level.
    """
    counts_by_level: dict[int, float] = {}
    seconds_by_level: dict[int, float] = {}
    for optimization_level in levels:
        level_start_time = time.perf_counter()
        init_stage = _cached_init_stage_pass_manager(int(optimization_level), approximation_degree, seed)
        optimized_circuit = init_stage.run(circuit) if init_stage is not None else circuit
        translated_circuit = translation_pass_manager.run(optimized_circuit)
        counts_by_level[int(optimization_level)] = float(count_two_qubit_gates(translated_circuit))
        seconds_by_level[int(optimization_level)] = time.perf_counter() - level_start_time
    return counts_by_level, seconds_by_level