"""
Unified evaluation package for Uni-MOSAIC (ICVGIP 2026).

Consolidates what was previously spread across src/evaluate*.py, scripts/ and
paper_dsaa/, so every number in the paper comes out of one protocol.
"""

from .features import (
    load_model_for_eval,
    extract_paired_features,
    ModelWrapper,
)
from .probes import knn_probe, linear_probe, evaluate_features

__all__ = [
    'load_model_for_eval',
    'extract_paired_features',
    'ModelWrapper',
    'knn_probe',
    'linear_probe',
    'evaluate_features',
]
