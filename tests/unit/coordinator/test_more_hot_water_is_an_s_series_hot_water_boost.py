"""On an S-series the hot-water boost is a number, More hot water, and EffektGuard drives it.

nibe_heatpump gives an S-series no lux switch. Its boost is `number.more_hot_water_40698`, where 1
started More hot water and 0 stopped it on a VVM S325 (the owner's forum thread, 2026-11-28 and 29).
Setup took a switch or a helper only, the boost was commanded with homeassistant.turn_on, which a
number does not answer, and read as on or off, which a number never is.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.const import STATE_UNKNOWN
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import (
    _async_register_services,
    _create_coordinator,
    _service_last_called,
)
from custom_components.effektguard.adapters.nibe_adapter import hot_water_boost_is_on
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import (
    ATTR_DURATION,
    CONF_NIBE_TEMP_LUX_ENTITY,
    DEFAULT_INDOOR_TEMP,
    DHW_BOOST_MIN_DURATION_MINUTES,
    DM_THRESHOLD_START,
    DOMAIN,
    NIBE_MORE_HOT_WATER_OFF,
    NIBE_MORE_HOT_WATER_ON,
    SERVICE_BOOST_DHW,
)

MORE_HOT_WATER = "number.more_hot_water_40698"
NOW = datetime(2026, 1, 15, 10, 0, 10, tzinfo=timezone.utc)
A_HOUSE_THAT_MAY_HAVE_A_BOOST = SimpleNamespace(
    degree_minutes=DM_THRESHOLD_START, indoor_temp=DEFAULT_INDOOR_TEMP
)


def _reads(value: int) -> str:
    """The state nibe_heatpump's number shows for a register value."""
    return str(float(value))


async def test_a_boost_writes_one_and_its_end_writes_zero(hass, freezer):
    freezer.move_to(NOW)
    written: list[int] = []

    async def set_value(call) -> None:
        written.append(call.data["value"])
        hass.states.async_set(MORE_HOT_WATER, _reads(call.data["value"]))

    assert await async_setup_component(hass, "homeassistant", {})
    hass.services.async_register("number", "set_value", set_value)
    hass.states.async_set(MORE_HOT_WATER, _reads(NIBE_MORE_HOT_WATER_OFF))
    entry = MockConfigEntry(
        domain=DOMAIN, data={CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER}, options={}
    )
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    coordinator.nibe.get_current_state = AsyncMock(return_value=A_HOUSE_THAT_MAY_HAVE_A_BOOST)
    hass.data[DOMAIN] = {entry.entry_id: coordinator}
    await _async_register_services(hass)
    _service_last_called.clear()

    with patch.object(coordinator, "async_request_refresh", AsyncMock()):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_BOOST_DHW,
            {ATTR_DURATION: DHW_BOOST_MIN_DURATION_MINUTES},
            blocking=True,
        )
    started = list(written)
    its_time_is_up = NOW + timedelta(minutes=DHW_BOOST_MIN_DURATION_MINUTES)
    await coordinator._end_user_dhw_boost_when_due(A_HOUSE_THAT_MAY_HAVE_A_BOOST, its_time_is_up)
    await coordinator.async_shutdown()
    _service_last_called.clear()

    assert (started, written) == (
        [NIBE_MORE_HOT_WATER_ON],
        [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF],
    ), f"More hot water was written {started} by the boost and {written} once its time was up"


@pytest.mark.parametrize(
    ("reading", "is_on"),
    [
        (_reads(NIBE_MORE_HOT_WATER_ON), True),
        (_reads(NIBE_MORE_HOT_WATER_OFF), False),
        (_reads(NIBE_MORE_HOT_WATER_ON + 1), None),
        (STATE_UNKNOWN, None),
    ],
    ids=["started", "stopped", "a value nobody has tried", "no reading"],
)
def test_only_the_two_tried_values_say_whether_it_runs(reading, is_on):
    """Any other value starts nothing and stops nothing: what it means on the pump is not known."""
    assert hot_water_boost_is_on(MORE_HOT_WATER, SimpleNamespace(state=reading)) is is_on


async def test_setup_takes_more_hot_water_as_the_boost_entity(hass):
    hass.states.async_set(MORE_HOT_WATER, _reads(NIBE_MORE_HOT_WATER_OFF))
    flow = EffektGuardConfigFlow()
    flow.hass = hass

    form = await flow.async_step_optional_sensors()

    form["data_schema"]({CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER})
