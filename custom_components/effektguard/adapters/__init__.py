"""Adapters for external integration interfaces."""

from .gespot_adapter import GESpotAdapter
from .nibe_adapter import NibeAdapter
from .weather_adapter import WeatherAdapter

# The heat pump's adapter, by the manufacturer that the model's profile names
PUMP_ADAPTERS = {NibeAdapter.manufacturer: NibeAdapter}

__all__ = ["GESpotAdapter", "NibeAdapter", "PUMP_ADAPTERS", "WeatherAdapter"]
