"""Reproducible synthetic benchmarks for functional causal estimators."""

from .dgp import BinaryHilbertData, BinaryPhaseData, ContinuousDoseData
from .estimators import CausalKRR, CausalKernelWeights

__all__ = [
    "BinaryHilbertData",
    "BinaryPhaseData",
    "CausalKRR",
    "CausalKernelWeights",
    "ContinuousDoseData",
]
