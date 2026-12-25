"""Heat pump model profiles for brand-specific optimization."""

from .registry import HeatPumpModelRegistry
from .base import HeatPumpProfile, ValidationResult
from .types import EffektGuardConfigDict, AdapterConfigDict
from .ivt import IvtAirX409Profile  # noqa: F401 - the import registers every IVT model
from .nibe import NibeF750Profile  # noqa: F401 - the import registers every NIBE model

__all__ = [
    "HeatPumpModelRegistry",
    "HeatPumpProfile",
    "ValidationResult",
    "EffektGuardConfigDict",
    "AdapterConfigDict",
]
