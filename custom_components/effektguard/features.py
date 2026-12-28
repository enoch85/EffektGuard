"""Which pumps have a feature: the one place that decides what is shown for a pump.

A setting, switch or sensor that asks for no feature is for every pump.
"""

from collections.abc import Callable
from typing import Final

from .models.base import HeatPumpProfile

FEATURES: Final[dict[str, Callable[[HeatPumpProfile], bool]]] = {
    # The pump reports how many minutes of hot water it has. An IVT does not
    "hot_water_minutes": lambda model: model.manufacturer == "NIBE",
    # Judged by limits in Hz. An IVT gives its compressor's speed in percent
    "compressor_health": lambda model: model.manufacturer == "NIBE",
    # An exhaust-air pump whose fan EffektGuard can speed up
    "airflow": lambda model: model.supports_exhaust_airflow,
}


def has_feature(model: HeatPumpProfile, feature: str | None) -> bool:
    """Whether a pump has a feature. None is no feature in particular: every pump has it."""
    return feature is None or FEATURES[feature](model)
