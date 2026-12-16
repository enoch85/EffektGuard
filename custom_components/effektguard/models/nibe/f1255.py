"""NIBE F1255 heat pump profile.

Inverter-controlled GSHP: the F1155's heat pump with a 180 litre water heater built in.
Available in 2 sizes in the source below: 1.5-6 kW and 3-12 kW.

Source: NIBE F1255 installer manual IHB EN 2008-5/331335 (UK 1x230V), chapter 12, read
2026-12-16. Every value this profile shares with the F1155 is the F1255's own printed value too:

- EN 14511 output data, F1255-12 column (p.71): the same four points as the F1155-12, digit for
  digit (5.06 kW / COP 4.87 at 0/35, 4.78 / 3.75 at 0/45, 6.33 / 6.12 at 10/35, 5.98 / 4.59 at
  10/45).
- "Heating capacity (PH)" 3 - 12 kW (p.71).
- "Rated heat output (Pdesignh), average climate" 12 kW for the F1255-12 (p.75).
- "Additional power" 1/2/3/4/5/6/7 kW for the F1255-12 1x230V (p.70).
- "The compressor provides a supply temperature up to 65 C, at 0 C incoming brine temperature"
  (p.73).
- The register map is the F1155's: the `nibe` library that Home Assistant's nibe_heatpump reads
  ships one file for both, `nibe/data/f1155_f1255.json` (43123 max frequency, 43084 immersion
  heater power, 40013 BT7, 40014 BT6).

What the built-in water heater adds, from the same manual. Nothing in EffektGuard reads these, so
they are recorded here and in docs/research/05_f1255.md, not as fields:

- Water heater volume "approx. 180 l" (p.71), 176 litres drawn off above 40 C (p.72).
- Both hot-water sensors are fitted: "Temperature sensor, hot water charging BT6" and
  "Temperature sensor, hot water top BT7" (component list, p.12). On an F1155, BT7 is optional.
- Hot-water factory settings, menu 5.1.1 (p.46): start 40 / 44 / 47 C and stop 44 / 48 / 51 C
  for economy / normal / luxury; periodic increase stops at 55 C.

NOT SOURCED for the F1255: the immersion heater's start (`immersion_start_dm`, -460, inherited).
Neither the manual nor the shared register map gives its factory value; see
docs/research/05_f1255.md. EffektGuard reads the real start off the immersion heater's power at
runtime, so the inherited value is only the starting point.
"""

from dataclasses import dataclass

from ..registry import HeatPumpModelRegistry
from .f1155 import NibeF1155Profile

F1255_12_SOURCE = (
    "NIBE F1255 installer manual, Output data according to EN 14511:2011, "
    "F1255-12 column. https://installer.nibe.eu/ "
    "(F1255: IHB EN 2008-5/331335 p.71, identical to the F1155-12 column of "
    "IHB EN 2008-5/331379 p.69 - the same heat pump with a water heater built in.)"
)


@HeatPumpModelRegistry.register("nibe_f1255")
@dataclass
class NibeF1255Profile(NibeF1155Profile):
    """NIBE F1255 Ground Source Heat Pump with built-in water heater (Inverter-controlled).

    **Available Sizes**: 1.5-6 kW, 3-12 kW (IHB EN 2008-5/331335)
    **Key Feature**: 180 litre water heater built in, BT6 and BT7 fitted

    Every heating value is the F1155's, inherited unchanged: the F1255's manual prints the same
    numbers (module docstring). Only identity and the source differ. Baseline: F1255-12.
    """

    model_name: str = "F1255"
    model_type: str = "F-series GSHP"

    datasheet_source: str = F1255_12_SOURCE
