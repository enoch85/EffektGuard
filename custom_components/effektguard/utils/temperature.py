"""A temperature in °C, the one unit that EffektGuard counts in.

One function for what a sensor says and for what the recorder kept of it. The tank's history was
read without it, and 114.8 °F (46 °C) was taken for the pump's high-temperature cycle.
"""

from typing import Any, Final

from homeassistant.const import UnitOfTemperature
from homeassistant.util.unit_conversion import TemperatureConverter

# How a sensor may name its unit. Discovery accepts one that leaves out the degree sign.
TEMPERATURE_UNITS: Final[dict[str, str]] = {
    **{unit: unit for unit in TemperatureConverter.VALID_UNITS},
    "C": UnitOfTemperature.CELSIUS,
    "F": UnitOfTemperature.FAHRENHEIT,
}


def to_celsius(value: float, unit: Any) -> float:
    """The value in °C. Without a unit, or with one that nobody knows, it is taken as °C."""
    source = TEMPERATURE_UNITS.get(str(unit), UnitOfTemperature.CELSIUS)
    if source == UnitOfTemperature.CELSIUS:
        return value
    # 33.8 °F is 1 °C, not 0.9999999999999984: a limit has to mean the same in both units
    return round(TemperatureConverter.convert(value, source, UnitOfTemperature.CELSIUS), 12)
