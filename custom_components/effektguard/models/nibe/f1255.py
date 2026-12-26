"""NIBE F1255 heat pump profile: the F1155 with a water heater built in."""

from dataclasses import dataclass

from ..registry import HeatPumpModelRegistry
from .f1155 import NibeF1155Profile


@HeatPumpModelRegistry.register("nibe_f1255")
@dataclass
class NibeF1255Profile(NibeF1155Profile):
    """NIBE F1255: every figure is the F1155's.

    Its installer manual prints the F1155's EN 14511 output data at every size.
    """

    model_name: str = "F1255"
    datasheet_source: str = (
        "NIBE F1255 installer manual IHB EN 331296-6 p.73, Output data according to "
        "EN 14511, F1255-12 column, power and COP at 50 Hz. https://installer.nibe.eu/"
    )
