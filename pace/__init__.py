"""PACE: Brain-Inspired Modular Architecture and Hardware-Aware Acceleration."""

from pace.backbones.registry import PaceBackboneModel
from pace.core.accounting import BatchCost, MANIFEST, account, resolve_config

__all__ = [
    "BatchCost",
    "MANIFEST",
    "PaceBackboneModel",
    "account",
    "resolve_config",
]
__version__ = "1.0.0"
