"""IVT AirX 409 heat pump profile.

AIR/WATER heat pump (outdoor monobloc) with the indoor unit AirModule E. Performance derives from
the EN 14511 rating points below; see RatingPoint in models/base.py. Every figure is in const.py,
with its source.
"""

from dataclasses import dataclass

from ...const import (
    IVT_AIRX_409_COMPRESSOR_START_DM,
    IVT_AIRX_409_EN14511_POINTS,
    IVT_AIRX_409_IMMERSION_HEATER_KW,
    IVT_AIRX_409_IMMERSION_START_DM,
    IVT_AIRX_409_SPEED_RANGE_PCT,
    IVT_AIRX_409_SUPPLY_MAX_C,
    IVT_AIRX_409_TBIV_C,
)
from ..base import HeatPumpProfile, RatingPoint
from ..nibe.f2040 import NibeF2040Profile
from ..registry import HeatPumpModelRegistry

AIRX_409_DATASHEET = tuple(
    RatingPoint(
        condition,
        source_temp_c=outdoor_c,
        flow_temp_c=flow_c,
        heat_output_kw=output_kw,
        cop=cop,
    )
    for condition, outdoor_c, flow_c, output_kw, cop in IVT_AIRX_409_EN14511_POINTS
)
_MILD, _COLD = AIRX_409_DATASHEET


@HeatPumpModelRegistry.register("ivt_airx_409")
@dataclass
class IvtAirX409Profile(HeatPumpProfile):
    """IVT AirX 409, sold as the Bosch CS7000iAW 9 OR-S too."""

    model_name: str = "AirX 409"
    manufacturer: str = "IVT"
    model_type: str = "AirX 400 air/water"
    setup_note: str = "9kW ASHP"

    immersion_start_dm: float = IVT_AIRX_409_IMMERSION_START_DM
    compressor_start_dm: float = IVT_AIRX_409_COMPRESSOR_START_DM

    datasheet_points: tuple[RatingPoint, ...] = AIRX_409_DATASHEET
    datasheet_source: str = 'IVT product sheet "IVT AirX 400", April 2018, "Teknisk fakta"'

    rated_power_kw: tuple[float, float] = (_MILD.heat_output_kw, _COLD.heat_output_kw)
    typical_electrical_range_kw: tuple[float, float] = (
        round(_MILD.heat_output_kw / _MILD.cop, 2),
        round(_COLD.heat_output_kw / _COLD.cop, 2),
    )  # PH/COP at those same points
    modulation_range: tuple[int, int] = IVT_AIRX_409_SPEED_RANGE_PCT
    modulation_type: str = "inverter"

    typical_cop_range: tuple[float, float] = (_COLD.cop, _MILD.cop)
    # Not IVT figures: those of the F2040, the other outdoor-air pump. IVT publishes neither. The
    # first is only shown as a sensor attribute, the second is not used.
    optimal_flow_delta: float = NibeF2040Profile.optimal_flow_delta
    min_flow_temp: float = NibeF2040Profile.min_flow_temp
    cop_curve: dict[float, float] = None

    bivalent_temp_c: float = IVT_AIRX_409_TBIV_C
    immersion_heater_kw: float = IVT_AIRX_409_IMMERSION_HEATER_KW
    supports_immersion_heating: bool = True
    supports_modulation: bool = True
    supports_weather_compensation: bool = True
    max_flow_temp: float = IVT_AIRX_409_SUPPLY_MAX_C

    def __post_init__(self):
        """The sheet's own W35 COPs: outdoor air is the source, as for the F2040."""
        self.cop_curve = {point.source_temp_c: point.cop for point in self.datasheet_points}
