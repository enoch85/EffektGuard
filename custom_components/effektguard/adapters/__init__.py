"""Adapters for external integration interfaces."""

from .gespot_adapter import GESpotAdapter
from .ivt_adapter import IvtAdapter
from .nibe_adapter import NibeAdapter
from .weather_adapter import WeatherAdapter

# The heat pump's adapter, by the manufacturer that the model's profile names
PUMP_ADAPTERS = {adapter.manufacturer: adapter for adapter in (NibeAdapter, IvtAdapter)}

__all__ = ["GESpotAdapter", "IvtAdapter", "NibeAdapter", "PUMP_ADAPTERS", "WeatherAdapter"]
