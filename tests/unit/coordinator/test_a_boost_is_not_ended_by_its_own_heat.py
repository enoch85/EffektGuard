"""The heat of a hot-water charge is not space heating demand.

Without a power meter the pump's power is estimated from its supply line, which a charge raises to
50-55 °C. That read as 6.25 kW of space heating, over the limit that holds hot water back: a boost
ended at its 15-minute minimum, and another compressor start finished the tank later.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.nibe_adapter import PumpState
from custom_components.effektguard.const import (
    DEFAULT_INDOOR_TEMP,
    DHW_READY_THRESHOLD,
    DM_THRESHOLD_START,
    DOMAIN,
    SPACE_HEATING_DEMAND_HIGH_THRESHOLD,
)

NOW = datetime(2026, 1, 15, 8, 30, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("estimated", "hot_water", "held_back"),
    [(True, True, False), (True, False, True), (True, None, True), (False, True, True)],
    ids=[
        "estimate, the pump heats hot water",
        "estimate, the pump heats the house",
        "estimate, the pump does not say",
        "a meter's reading",
    ],
)
async def test_only_space_heating_holds_hot_water_back(
    hass, freezer, estimated, hot_water, held_back
):
    freezer.move_to(NOW)
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"nibe_temp_lux_entity": "switch.temporary_lux_50004"},
        options={"dhw_morning_enabled": False, "dhw_evening_enabled": False},
    )
    entry.add_to_hass(hass)
    hass.states.async_set("switch.temporary_lux_50004", "on")
    coordinator = await _create_coordinator(hass, entry)
    coordinator.nibe.get_current_state = AsyncMock(
        return_value=PumpState(
            outdoor_temp=0.0,
            indoor_temp=DEFAULT_INDOOR_TEMP,
            supply_temp=55.0,
            return_temp=50.0,
            degree_minutes=2 * DM_THRESHOLD_START,
            current_offset=0.0,
            is_heating=not hot_water,
            is_hot_water=hot_water,
            timestamp=NOW,
            dhw_top_temp=DHW_READY_THRESHOLD,
            power_kw=2 * SPACE_HEATING_DEMAND_HIGH_THRESHOLD,
            power_is_estimated=estimated,
        )
    )

    data = await coordinator._read_and_decide(apply=False)
    await coordinator.async_shutdown()

    reason = data["dhw_planning"]["priority_reason"]
    assert (reason == "HIGH_SPACE_HEATING_DEMAND") is held_back
