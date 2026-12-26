"""On an S-series the hot-water boost is a number, More hot water, and EffektGuard drives it.

nibe_heatpump gives an S-series no lux switch. Its boost is `number.more_hot_water_40698`, where 1
started More hot water and 0 stopped it on a VVM S325 (the owner's forum thread, 2026-11-28 and 29).
Setup took a switch or a helper only, the boost was commanded with homeassistant.turn_on, which a
number does not answer, and read as on or off, which a number never is.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.const import STATE_OFF, STATE_UNKNOWN
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import (
    _async_register_services,
    _create_coordinator,
    _service_last_called,
)
from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import (
    ATTR_DURATION,
    CONF_NIBE_ENTITY,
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


@pytest.fixture
async def more_hot_water(hass, freezer):
    """EffektGuard on a pump whose boost is More hot water, and every value written to it."""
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
    coordinator.setup_lux_listener()
    hass.data[DOMAIN] = {entry.entry_id: coordinator}
    await _async_register_services(hass)
    _service_last_called.clear()
    yield coordinator, written
    await coordinator.async_shutdown()
    _service_last_called.clear()


async def _boost_dhw(hass, coordinator) -> None:
    with patch.object(coordinator, "async_request_refresh", AsyncMock()):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_BOOST_DHW,
            {ATTR_DURATION: DHW_BOOST_MIN_DURATION_MINUTES},
            blocking=True,
        )


async def test_a_boost_writes_one_and_its_end_writes_zero(hass, more_hot_water):
    coordinator, written = more_hot_water
    await _boost_dhw(hass, coordinator)
    started = list(written)
    its_time_is_up = NOW + timedelta(minutes=DHW_BOOST_MIN_DURATION_MINUTES)

    await coordinator._end_user_dhw_boost_when_due(A_HOUSE_THAT_MAY_HAVE_A_BOOST, its_time_is_up)

    assert (started, written) == (
        [NIBE_MORE_HOT_WATER_ON],
        [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF],
    ), f"More hot water was written {started} by the boost and {written} once its time was up"


@pytest.mark.parametrize(
    "ends_it",
    [
        lambda coordinator: coordinator.async_shutdown(),
        lambda coordinator: coordinator._hot_water_without_a_reading(),
        lambda coordinator: coordinator._apply_dhw_control(None, None, NOW),
    ],
    ids=["the entry unloads", "the pump cannot be read", "the optimiser has no decision"],
)
async def test_a_boost_effektguard_started_is_stopped_with_zero(more_hot_water, ends_it):
    coordinator, written = more_hot_water
    await coordinator._set_temporary_lux(True)

    await ends_it(coordinator)

    assert written == [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF]


async def test_a_boost_the_household_starts_after_a_zero_is_left_running(hass, more_hot_water):
    coordinator, written = more_hot_water
    await _boost_dhw(hass, coordinator)
    for the_household_writes in (NIBE_MORE_HOT_WATER_OFF, NIBE_MORE_HOT_WATER_ON):
        hass.states.async_set(MORE_HOT_WATER, _reads(the_household_writes))
        await hass.async_block_till_done()

    await coordinator.async_shutdown()

    assert written == [NIBE_MORE_HOT_WATER_ON], f"the household's boost was written {written[1:]}"


@pytest.mark.parametrize("a_boost_dhw", [True, False], ids=["boost_dhw past its time", "our own"])
async def test_a_boost_that_cannot_be_read_is_left_until_it_can(
    hass, freezer, more_hot_water, a_boost_dhw
):
    coordinator, written = more_hot_water
    if a_boost_dhw:
        await _boost_dhw(hass, coordinator)
        freezer.move_to(NOW + timedelta(minutes=DHW_BOOST_MIN_DURATION_MINUTES))
    else:
        await coordinator._set_temporary_lux(True)

    hass.states.async_set(MORE_HOT_WATER, STATE_UNKNOWN)
    await coordinator._hot_water_without_a_reading()
    while_unread = list(written)
    hass.states.async_set(MORE_HOT_WATER, _reads(NIBE_MORE_HOT_WATER_ON))
    await coordinator._hot_water_without_a_reading()

    assert (while_unread, written) == (
        [NIBE_MORE_HOT_WATER_ON],
        [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF],
    ), f"written {while_unread} while it could not be read, {written} once it read on again"


@pytest.mark.parametrize(
    ("reading", "is_on"),
    [
        (_reads(NIBE_MORE_HOT_WATER_ON), True),
        (_reads(NIBE_MORE_HOT_WATER_OFF), False),
        (_reads(NIBE_MORE_HOT_WATER_ON + 1), None),
        (STATE_UNKNOWN, None),
    ],
    ids=["started", "stopped", "an unsupported value", "no reading"],
)
def test_only_one_and_zero_read_as_on_and_off(reading, is_on):
    """Any other value says neither: what it means on the pump is not known."""
    adapter = NibeAdapter(MagicMock(), {})
    assert adapter.hot_water_boost_is_on(MORE_HOT_WATER, SimpleNamespace(state=reading)) is is_on


@pytest.mark.parametrize(
    "step", ["async_step_optional_sensors", "async_step_reconfigure"], ids=["setup", "Reconfigure"]
)
async def test_setup_takes_more_hot_water_as_the_boost_entity(hass, step):
    hass.states.async_set(MORE_HOT_WATER, _reads(NIBE_MORE_HOT_WATER_OFF))
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    flow._get_reconfigure_entry = MagicMock(return_value=MockConfigEntry(domain=DOMAIN, data={}))

    form = await getattr(flow, step)()

    form["data_schema"]({CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER})


@pytest.mark.parametrize(
    ("also_there", "the_offset_is", "suggested"),
    [
        (
            [
                ("number", "nibe_heatpump", "pump-40226", "mer_vv_minuter", "this pump"),
                ("number", "nibe_heatpump", "other-40698", "the_other_pumps", "another pump"),
            ],
            "this pump",
            "number.mer_vv",
        ),
        (
            [("switch", "myuplink", "f750-50004", "f750_temporary_lux", None)],
            "this pump",
            "switch.f750_temporary_lux",
        ),
        ([], "another pump", None),
        ([("number", "modbus", "pump-40698", "something_else", None)], "a template", None),
    ],
    ids=["this pump's", "a lux switch is there", "another pump's offset", "a template's offset"],
)
async def test_setup_suggests_more_hot_water_for_the_pump_it_belongs_to(
    hass, also_there, the_offset_is, suggested
):
    """Found by the register that ends nibe_heatpump's unique id, whatever it is called, and only
    with an offset entity from the same pump. More hot water (Number of minutes), 40226, sits
    next to it and is not the boost."""
    registry = er.async_get(hass)
    pumps = {
        name: MockConfigEntry(domain="nibe_heatpump") for name in ("this pump", "another pump")
    }
    for pump in pumps.values():
        pump.add_to_hass(hass)
    there = [
        registry.async_get_or_create(
            domain, platform, unique_id, suggested_object_id=object_id, config_entry=pumps.get(pump)
        )
        for domain, platform, unique_id, object_id, pump in also_there
    ]
    there.append(
        registry.async_get_or_create(
            "number",
            "nibe_heatpump",
            "pump-40698",
            suggested_object_id="mer_vv",
            config_entry=pumps["this pump"],
        )
    )
    # The other numbers are found before the boost, and a switch after it
    for entity in sorted(there, key=lambda entity: entity.domain):
        reads = STATE_OFF if entity.domain == "switch" else _reads(NIBE_MORE_HOT_WATER_OFF)
        hass.states.async_set(entity.entity_id, reads)
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    flow._data[CONF_NIBE_ENTITY] = registry.async_get_or_create(
        "number",
        "nibe_heatpump" if the_offset_is in pumps else "template",
        "offset",
        config_entry=pumps.get(the_offset_is),
    ).entity_id

    form = await flow.async_step_optional_sensors()

    found = {
        str(field): field.description["suggested_value"]
        for field in form["data_schema"].schema
        if field.description
    }
    assert found.get(CONF_NIBE_TEMP_LUX_ENTITY) == suggested, found
