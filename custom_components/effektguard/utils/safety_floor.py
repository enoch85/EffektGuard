"""The safety floor: the room temperature under which the safety layer calls for full heat.

The owner sets it in the options, MIN_TEMP_LIMIT_LOWEST to MIN_TEMP_LIMIT, MIN_TEMP_LIMIT when not
set. The engine, the hot-water scheduler and the thermostat all read it here, so they cannot
disagree about where it is, and a stored value outside that range is held to it.

The lowest target is one DEFAULT_TOLERANCE above the floor (audit F-085): a target at the floor puts
half its own comfort band inside the emergency zone, and the comfort and safety layers then fight
each other, MIN_OFFSET to MAX_OFFSET, on a real compressor.

tests/unit/test_you_cannot_ask_for_a_temperature_the_system_will_fight.py
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ..const import (
    CONF_MIN_TEMP_LIMIT,
    DEFAULT_TOLERANCE,
    MIN_TEMP_LIMIT,
    MIN_TEMP_LIMIT_LOWEST,
)


def safety_floor_of(config: Mapping[str, Any]) -> float:
    """The configured safety floor, MIN_TEMP_LIMIT when it is not set or not a number."""
    try:
        floor = float(config.get(CONF_MIN_TEMP_LIMIT, MIN_TEMP_LIMIT))
    except (TypeError, ValueError):
        return MIN_TEMP_LIMIT
    if not math.isfinite(floor):
        return MIN_TEMP_LIMIT
    return min(max(floor, MIN_TEMP_LIMIT_LOWEST), MIN_TEMP_LIMIT)


def lowest_target_for(floor: float) -> float:
    """The lowest target the system can hold above this safety floor."""
    return floor + DEFAULT_TOLERANCE
