"""Utility functions for feature extraction and circuit loading.

Provides methods to load OpenQASM 2.0 circuits and compute explanatory variables,
including structural properties and SuperMarq features. These metrics serve
as the input explanatory-variables for the machine learning models.
"""

import os
import logging
import numpy as np
import networkx as nx
from collections import defaultdict
from qiskit import QuantumCircuit, qasm2
from qiskit.converters import circuit_to_dag

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("qiskit_utils")

# Standard list of OpenQASM 2.0 gates from mqt-predictor
# Source: https://github.com/Qiskit/qiskit-terra/blob/main/qiskit/qasm/libs/qelib1.inc
OPENQASM_GATES = [
    "u3", "u2", "u1", "cx", "id", "u0", "u", "p", "x", "y", "z", "h", "s", "sdg",
    "t", "tdg", "rx", "ry", "rz", "sx", "sxdg", "cz", "cy", "swap", "ch", "ccx",
    "cswap", "crx", "cry", "crz", "cu1", "cp", "cu3", "csx", "cu", "rxx", "rzz",
    "rccx", "rc3x", "c3x", "c3sqrtx", "c4x",
]


def load_qasm_circuit(file_path: str) -> QuantumCircuit:
    """Loads an OpenQASM 2.0 file into a Qiskit QuantumCircuit.

    Args:
        file_path: Absolute or relative path to the .qasm file.

    Returns:
        A Qiskit QuantumCircuit object.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        RuntimeError: If Qiskit fails to parse the QASM file.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Circuit file not found: {file_path}")

    try:
        circuit = qasm2.load(
            filename=file_path,
            custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
            include_path=[os.path.dirname(file_path)]
        )
        return circuit
    except Exception as parsing_error:
        raise RuntimeError(f"Failed to parse QASM file {file_path}: {parsing_error}")


def compute_supermarq_features(circuit: QuantumCircuit) -> dict:
    """Calculates SuperMarq performance metrics for a quantum circuit.

    These features quantify application-level properties like parallelism,
    communication, and entanglement. They help the ML model distinguish
    between different classes of quantum algorithms.

    Adapted from mqt-predictor and SuperMarq-benchmarks.

    Args:
        circuit: The quantum circuit to analyze.

    Returns:
        A dictionary containing the five SuperMarq features as floats. An empty
        (zero-qubit) circuit legitimately yields all zeros; a genuine calculation
        failure instead yields NaN for every feature, so the two are
        distinguishable downstream.

    Adapted from mqt-predictor / SuperMarq-benchmarks.
    https://github.com/munich-quantum-toolkit/predictor/blob/main/src/mqt/predictor/utils.py
    https://github.com/Infleqtion/client-superstaq/blob/91d947f8cc1d99f90dca58df5248d9016e4a5345/supermarq-benchmarks/supermarq/converters.py
    """
    supermarq_features = {}

    try:
        if circuit.num_qubits == 0:
            return {feature_name: 0.0 for feature_name in ['program_communication', 'critical_depth',
                                                           'entanglement_ratio', 'parallelism', 'liveness']}

        dag = circuit_to_dag(circuit)
        dag.remove_all_ops_named("barrier")

        num_qubits = circuit.num_qubits
        num_gates = len(dag.gate_nodes())
        depth = dag.depth()

        # Program Communication
        # Average qubit degree / degree of a complete graph
        qubit_connectivity_graph = nx.Graph()
        for circuit_instruction in dag.two_qubit_ops():
            first_qubit, second_qubit = circuit_instruction.qargs
            # qiskit.circuit.QuantumCircuit.find_bit returns a BitLocation, we need the index
            first_qubit_index = circuit.find_bit(first_qubit).index
            second_qubit_index = circuit.find_bit(second_qubit).index
            qubit_connectivity_graph.add_edge(first_qubit_index, second_qubit_index)

        degree_sum = sum(dict(qubit_connectivity_graph.degree()).values())
        if num_qubits > 1:
            supermarq_features['program_communication'] = degree_sum / (num_qubits * (num_qubits - 1))
        else:
            supermarq_features['program_communication'] = 0.0

        # Liveness
        # Sum of active entries in liveness matrix / (num_qubits * depth)
        if depth > 0:
            activity_matrix = np.zeros((num_qubits, depth))
            for layer_index, circuit_layer in enumerate(dag.layers()):
                # layer['partition'] contains the list of instructions in this layer
                for circuit_instruction in circuit_layer["partition"]:
                    for qubit in circuit_instruction:
                        target_qubit_index = circuit.find_bit(qubit).index
                        activity_matrix[target_qubit_index, layer_index] = 1
            supermarq_features['liveness'] = np.sum(activity_matrix) / (num_qubits * depth)
        else:
            supermarq_features['liveness'] = 0.0

        # Parallelism
        # Measure of how many gates are executed in parallel on average
        if num_qubits > 1 and depth > 0:
            # Formula: max( ( (gates/depth) - 1 ) / (num_qubits - 1), 0 )
            raw_parallelism_metric = ((num_gates / depth) - 1) / (num_qubits - 1)
            supermarq_features['parallelism'] = max(raw_parallelism_metric, 0)
        else:
            supermarq_features['parallelism'] = 0.0

        # Entanglement Ratio
        # Ratio of 2-qubit gates to total gates
        num_2q_gates = len(dag.two_qubit_ops())
        if num_gates > 0:
            supermarq_features['entanglement_ratio'] = num_2q_gates / num_gates
        else:
            supermarq_features['entanglement_ratio'] = 0.0

        # Critical Depth
        # # of 2-qubit gates along the critical path / total # of 2-qubit gates
        if num_2q_gates > 0:
            longest_paths = dag.count_ops_longest_path()
            # Sum counts of all operations that are actually 2-qubit gates
            two_qubit_op_names = {dag_operation.name for dag_operation in dag.two_qubit_ops()}
            critical_path_2q_gate_count = sum(longest_paths.get(op_name, 0) for op_name in two_qubit_op_names)
            supermarq_features['critical_depth'] = critical_path_2q_gate_count / num_2q_gates
        else:
            supermarq_features['critical_depth'] = 0.0

    except Exception as feature_calculation_error:
        logger.error(
            "Failed to calculate SuperMarq features (num_qubits=%d, depth=%d); "
            "emitting NaN for all SuperMarq features: %s",
            circuit.num_qubits, circuit.depth(), feature_calculation_error,
        )
        return {feature_name: float("nan") for feature_name in ['program_communication', 'critical_depth',
                                                                'entanglement_ratio', 'parallelism', 'liveness']}

    return supermarq_features


def get_explanatory_variables(circuit: QuantumCircuit) -> dict:
    """Extracts the full suite of explanatory variables for a circuit.

    Aggregates basic Qiskit statistics, structural properties, gate counts,
    and SuperMarq features into a single flat dictionary. This serves as
    the raw feature row for the dataset.

    Args:
        circuit: The quantum circuit to analyze.

    Returns:
        A dictionary mapping feature names to their float values.
    """
    explanatory_variables_dict = {}

    # Basic Circuit Properties
    explanatory_variables_dict['num_qubits'] = float(circuit.num_qubits)
    explanatory_variables_dict['num_clbits'] = float(circuit.num_clbits)
    explanatory_variables_dict['num_ancillas'] = float(circuit.num_ancillas)
    explanatory_variables_dict['depth'] = float(circuit.depth())
    explanatory_variables_dict['width'] = float(circuit.width())
    explanatory_variables_dict['size'] = float(circuit.size())

    # Advanced Structural Properties (From QuantumCircuit API)
    explanatory_variables_dict['num_parameters'] = float(circuit.num_parameters)

    # Global phase is usually 0.0 or a float.
    explanatory_variables_dict['global_phase'] = float(circuit.global_phase)

    # Separability metrics
    explanatory_variables_dict['num_connected_components'] = float(circuit.num_connected_components())

    explanatory_variables_dict['num_unitary_factors'] = float(circuit.num_unitary_factors())

    # Non-local gates
    explanatory_variables_dict['num_nonlocal_gates'] = float(circuit.num_nonlocal_gates())

    # Control Flow / Dynamic Circuits
    explanatory_variables_dict['has_control_flow'] = 1.0 if circuit.has_control_flow_op() else 0.0

    # Real-time variables (Dynamic circuits)
    explanatory_variables_dict['num_vars'] = float(circuit.num_vars)

    # Gate Counts
    gate_type_counts = circuit.count_ops()
    for gate_name in OPENQASM_GATES:
        explanatory_variables_dict[gate_name] = float(gate_type_counts.get(gate_name, 0))

    # SuperMarq Features
    supermarq_features = compute_supermarq_features(circuit)
    explanatory_variables_dict.update(supermarq_features)

    # Manual Aggregations
    multi_qubit_gate_counts_by_width = defaultdict(int)
    for instruction in circuit.data:
        instruction_qubit_width = len(instruction.qubits)
        multi_qubit_gate_counts_by_width[instruction_qubit_width] += 1

    explanatory_variables_dict['2q_gate_count'] = float(multi_qubit_gate_counts_by_width.get(2, 0))
    explanatory_variables_dict['3q_gate_count'] = float(multi_qubit_gate_counts_by_width.get(3, 0))

    return explanatory_variables_dict

