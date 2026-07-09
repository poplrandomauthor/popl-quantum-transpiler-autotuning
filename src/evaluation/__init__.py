"""Evaluation pipeline.

Modules here consume the generated dataset and the tuned ML pipelines to
produce the paper's evaluation artefacts: Qiskit O0..O3 comparisons, per-MQT
category tables, per-algorithm subgroup slices, and (via ml.shap_analysis)
SHAP feature-importance output.
"""
