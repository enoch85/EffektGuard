"""NIBE heat pump model profiles.

Supported models:
- F730: 6kW ASHP (widely used, replaced by F735 in current lineup)
- F750: 8kW ASHP (widely used, not in current NIBE lineup)
- F1155: 4-12kW GSHP mid-range (F-series, local Modbus/NibeGW users - issue #18)
- F1255: the F1155 with a 180 litre water heater built in
- F2040: 12-16kW ASHP (widely used, not in current NIBE lineup)
- S1155: 3-12kW GSHP mid-range (VERIFIED - current NIBE model)
- S735: exhaust air, S-series (current NIBE model)
"""

from .f730 import NibeF730Profile
from .f750 import NibeF750Profile
from .f1155 import NibeF1155Profile
from .f1255 import NibeF1255Profile
from .f2040 import NibeF2040Profile
from .s1155 import NibeS1155Profile
from .s735 import NibeS735Profile

__all__ = [
    "NibeF730Profile",
    "NibeF750Profile",
    "NibeF1155Profile",
    "NibeF1255Profile",
    "NibeF2040Profile",
    "NibeS1155Profile",
    "NibeS735Profile",
]
