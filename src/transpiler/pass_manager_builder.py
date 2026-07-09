import logging
from qiskit.transpiler import PassManager
from qiskit.transpiler.optimization_metric import OptimizationMetric
from qiskit.transpiler.passes import (
    # Decomposition
    Unroll3qOrMore,
    # Analysis
    Collect1qRuns, CommutationAnalysis, Collect2qBlocks, CollectMultiQBlocks,
    # LocalCleanup
    InverseCancellation, CommutativeInverseCancellation,
    RemoveIdentityEquivalent, RemoveFinalReset, RemoveResetInZeroState,
    RemoveDiagonalGatesBeforeMeasure, ResetAfterMeasureSimplification,
    OptimizeSwapBeforeMeasure, ContractIdleWiresInControlFlow, LightCone,
    # Commutation
    CommutativeCancellation, CommutativeOptimization,
    # Aggregation
    CollectCliffords, CollectLinearFunctions, ConsolidateBlocks,
    OptimizeCliffords, Split2QUnitaries,
    # GlobalOptimization
    OptimizeAnnotated, TemplateOptimization,
    # OneQubitOptimization
    Optimize1qGates, Optimize1qGatesDecomposition, Optimize1qGatesSimpleCommutation,
    # Synthesis (Mandatory Injections)
    HighLevelSynthesis, UnitarySynthesis,
)

logger = logging.getLogger("pass_manager_builder")


class CustomPassManagerBuilder:
    """Constructs a legally ordered Qiskit PassManager from a binary configuration vector.

    This builder enforces a 3-layer execution strategy: dependency chains,
    strategy buckets, and mandatory synthesis. It ensures that passes are
    applied in a valid order and that high-level objects are
    properly synthesized back into standard gates.
    """

    PASS_MAP = {
        # Decomposition
        "Unroll3qOrMore": Unroll3qOrMore,
        # Analysis
        "Collect1qRuns": Collect1qRuns, "Collect2qBlocks": Collect2qBlocks,
        "CollectMultiQBlocks": CollectMultiQBlocks, "CommutationAnalysis": CommutationAnalysis,
        # LocalCleanup
        "InverseCancellation": InverseCancellation,
        "CommutativeInverseCancellation": CommutativeInverseCancellation,
        "RemoveDiagonalGatesBeforeMeasure": RemoveDiagonalGatesBeforeMeasure,
        "RemoveIdentityEquivalent": RemoveIdentityEquivalent,
        "RemoveFinalReset": RemoveFinalReset, "RemoveResetInZeroState": RemoveResetInZeroState,
        "ResetAfterMeasureSimplification": ResetAfterMeasureSimplification,
        "OptimizeSwapBeforeMeasure": OptimizeSwapBeforeMeasure,
        "ContractIdleWiresInControlFlow": ContractIdleWiresInControlFlow, "LightCone": LightCone,
        # Commutation
        "CommutativeCancellation": CommutativeCancellation,
        "CommutativeOptimization": CommutativeOptimization,
        # Aggregation
        "CollectCliffords": CollectCliffords, "CollectLinearFunctions": CollectLinearFunctions,
        "ConsolidateBlocks": ConsolidateBlocks, "OptimizeCliffords": OptimizeCliffords,
        "Split2QUnitaries": Split2QUnitaries,
        # GlobalOptimization
        "OptimizeAnnotated": OptimizeAnnotated,
        "TemplateOptimization": TemplateOptimization,
        # OneQubitOptimization
        "Optimize1qGates": Optimize1qGates,
        "Optimize1qGatesDecomposition": Optimize1qGatesDecomposition,
        "Optimize1qGatesSimpleCommutation": Optimize1qGatesSimpleCommutation,
    }

    # Strategy Buckets Mapping (alphabetical within each bucket). Execution order
    # mirrors Qiskit's init stage: decompose -> analyse -> cheap local rewrites ->
    # commutation cancellation -> expensive block aggregation -> global -> single-qubit polish.
    STRATEGY_BUCKETS = {
        "Decomposition": ["Unroll3qOrMore"],
        "Analysis": ["Collect1qRuns", "Collect2qBlocks", "CollectMultiQBlocks", "CommutationAnalysis"],
        "LocalCleanup": ["CommutativeInverseCancellation", "ContractIdleWiresInControlFlow",
                         "InverseCancellation", "LightCone", "OptimizeSwapBeforeMeasure",
                         "RemoveDiagonalGatesBeforeMeasure", "RemoveFinalReset",
                         "RemoveIdentityEquivalent", "RemoveResetInZeroState",
                         "ResetAfterMeasureSimplification"],
        "Commutation": ["CommutativeCancellation", "CommutativeOptimization"],
        "Aggregation": ["CollectCliffords", "CollectLinearFunctions", "ConsolidateBlocks",
                        "OptimizeCliffords", "Split2QUnitaries"],
        "GlobalOptimization": ["OptimizeAnnotated", "TemplateOptimization"],
        "OneQubitOptimization": ["Optimize1qGates", "Optimize1qGatesDecomposition",
                                 "Optimize1qGatesSimpleCommutation"],
    }

    def __init__(self, config_dict: dict):
        """Initializes the builder.

                Args:
                    config_dict: A dictionary mapping pass names to boolean activation flags.
        """
        self.active_passes = {k for k, v in config_dict.items() if v is True}
        self.added_passes = set()
        self.pm = PassManager()

    def build(self) -> PassManager:
        """Orchestrates pass routing based on strategy buckets.

        Returns:
            A fully constructed and ordered Qiskit PassManager.
        """
        bucket_order = ["Decomposition", "Analysis", "LocalCleanup", "Commutation",
                        "Aggregation", "GlobalOptimization", "OneQubitOptimization"]

        # Defer prerequisite analysis passes for ConsolidateBlocks.
        # This prevents them from executing too early during the standard Analysis phase,
        # ensuring they run immediately before consolidation where their data is needed.
        deferred_for_anchor = set()
        if "ConsolidateBlocks" in self.active_passes:
            deferred_for_anchor.update(["Collect1qRuns", "Collect2qBlocks", "CollectMultiQBlocks"])

        for bucket_name in bucket_order:
            for pass_name in self.STRATEGY_BUCKETS[bucket_name]:
                # Only process passes that are active in the configuration and haven't been added yet
                if pass_name in self.active_passes and pass_name not in self.added_passes:

                    # Skip if the pass belongs to an active dependency chain that will pull it in later
                    if pass_name in deferred_for_anchor:
                        continue

                    self._route_pass(pass_name)

        return self.pm

    def _route_pass(self, pass_name: str):
        """Routes high-level anchor passes to their dedicated dependency chain handlers.

        Args:
            pass_name: The name of the pass to route.
        """
        if pass_name == "ConsolidateBlocks":
            self._handle_consolidate_blocks_chain()
        elif pass_name == "CollectCliffords":
            self._handle_collect_cliffords_chain()
        elif pass_name == "CollectLinearFunctions":
            self._handle_linear_functions_chain()
        else:
            self._handle_standard_pass(pass_name)

    def _append_pass(self, pass_name: str, instance):
        """Appends a pass to the PassManager and marks it as added.

        Args:
            pass_name: The string identifier of the pass.
            instance: The instantiated Qiskit pass object.
        """
        self.pm.append(instance)
        self.added_passes.add(pass_name)

    # LAYER 1 & 3: DEPENDENCY CHAINS & SYNTHESIS
    def _handle_consolidate_blocks_chain(self):
        """Enforces strict sequential execution for the Unitary consolidation chain."""

        # Pre-requisite Analysis Passes
        # ConsolidateBlocks requires specific analysis data to function.
        # We enforce these prerequisites right before the anchor pass runs.
        # This enforcing is not necessery as YASA produces correct samples that enforce cross-tree constraints.
        # Enforcing is legacy behaviour.
        if "Collect1qRuns" not in self.added_passes:
            self._append_pass("Collect1qRuns", self.PASS_MAP["Collect1qRuns"]())

        # should not happen via cross-tree constraints, but for sanity.
        if "Collect2qBlocks" in self.active_passes and "Collect2qBlocks" not in self.added_passes:
            self._append_pass("Collect2qBlocks", self.PASS_MAP["Collect2qBlocks"]())
        elif "CollectMultiQBlocks" in self.active_passes and "CollectMultiQBlocks" not in self.added_passes:
            self._append_pass("CollectMultiQBlocks", self.PASS_MAP["CollectMultiQBlocks"]())

        # The Core Anchor Pass
        self._append_pass("ConsolidateBlocks", self.PASS_MAP["ConsolidateBlocks"]())

        # Layer 1 Override: Pull independent passes forward if they rely on Unitaries
        if "Split2QUnitaries" in self.active_passes and "Split2QUnitaries" not in self.added_passes:
            self._append_pass("Split2QUnitaries", self.PASS_MAP["Split2QUnitaries"]())

        # Mandatory Synthesis (Layer 3)
        self.pm.append(UnitarySynthesis(approximation_degree=1.0))

    def _handle_collect_cliffords_chain(self):
        """Enforces strict sequential execution for the Clifford aggregation chain."""
        # The Core Anchor Pass
        self._append_pass("CollectCliffords", self.PASS_MAP["CollectCliffords"]())

        # Layer 1 Override: Pull OptimizeCliffords forward
        if "OptimizeCliffords" in self.active_passes and "OptimizeCliffords" not in self.added_passes:
            self._append_pass("OptimizeCliffords", self.PASS_MAP["OptimizeCliffords"]())

        # Mandatory Synthesis (Layer 3)
        self.pm.append(HighLevelSynthesis(optimization_metric=OptimizationMetric.COUNT_2Q))

    def _handle_linear_functions_chain(self):
        """Handles Linear Function aggregation and mandatory synthesis."""
        self._append_pass("CollectLinearFunctions", self.PASS_MAP["CollectLinearFunctions"]())

        # Mandatory Synthesis (Layer 3)
        self.pm.append(HighLevelSynthesis(optimization_metric=OptimizationMetric.COUNT_2Q))

    # LAYER 2: STANDARD PASS EXECUTION
    def _handle_standard_pass(self, pass_name: str):
        """Instantiates and appends standalone passes.

        Args:
            pass_name: The name of the pass to instantiate.
        """
        # We intentionally omit a target_basis here to allow Qiskit to use
        # maximally compact intermediate representations
        # during the optimization loop. Final basis translation happens post-optimization.
        self._append_pass(pass_name, self.PASS_MAP[pass_name]())


def build_pass_manager(config_dict: dict) -> PassManager:
    """Translates a binary configuration dictionary into an ordered Qiskit PassManager.

    Args:
        config_dict: A dictionary mapping pass names to boolean activation flags.

    Returns:
        An ordered Qiskit PassManager instance.
    """
    builder = CustomPassManagerBuilder(config_dict)
    return builder.build()


def get_pass_names(task_obj) -> list[str]:
    """Recursively extracts concrete pass names from a PassManager task tree.

    Args:
        task_obj: A Qiskit PassManager task tree, FlowController, or generic pass.

    Returns:
        A flattened list of pass names for logging and diagnostics.
    """

    # Qiskit's task structure is nested. We walk the tree recursively
    # to flatten lists, extract tasks from FlowControllers, and grab the names
    # of concrete passes.
    names: list[str] = []

    if isinstance(task_obj, (list, tuple)):
        for item in task_obj:
            names.extend(get_pass_names(item))
    elif hasattr(task_obj, "tasks"):
        names.extend(get_pass_names(task_obj.tasks))
    elif hasattr(task_obj, "name") and callable(task_obj.name):
        names.append(task_obj.name())
    else:
        names.append(type(task_obj).__name__)

    return names