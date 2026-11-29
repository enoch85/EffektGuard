"""An S-series pump's "More hot water" is a number, and it is a hot-water boost EffektGuard drives.

nibe_heatpump gives an S-series pump no temporary-lux switch. Its boost is "More hot water", holding
register 697 in the pump's own register export, which nibe_heatpump shows as
`number.more_hot_water_40698` (nibe 2.25.0, all eleven S-series lists). On a VVM S325 writing 1
started More hot water, with a 60-minute limit on the pump's display, and writing 0 stopped it the
same second (the owner's forum thread, 2026-11-28 and 29). Other S-series owners read 2 and 127
while it runs, so any value above 0 is a boost that runs.

Setup accepted a switch or a helper only. The boost was commanded with `homeassistant.turn_on`,
which a number does not answer, and read as on or off, which a number never is: the boost_dhw
service reported a boost it never started, and the optimiser did nothing at all.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import voluptuous as vol
from homeassistant.const import STATE_UNKNOWN
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import (
    _async_register_services,
    _create_coordinator,
    _service_last_called,
    async_setup_entry,
)
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import (
    ATTR_DURATION,
    CONF_NIBE_TEMP_LUX_ENTITY,
    DHW_BOOST_MIN_DURATION_MINUTES,
    DHW_MIN_RUN_MINUTES,
    DOMAIN,
    NIBE_HEATPUMP_PLATFORM,
    NIBE_MORE_HOT_WATER_OFF,
    NIBE_MORE_HOT_WATER_ON,
    SERVICE_BOOST_DHW,
)
from custom_components.effektguard.coordinator import EffektGuardCoordinator
from custom_components.effektguard.optimization.decision_engine import OptimizationDecision

from tests.conftest import create_mock_hass

MORE_HOT_WATER = "number.more_hot_water_40698"
MINUTES = "number.more_hot_water_number_of_minutes_40226"
LUX_SWITCH = "switch.f750_temporary_lux_50004"
NOW = datetime(2026, 1, 15, 10, 0, 10, tzinfo=timezone.utc)
A_SAFE_HOUSE = SimpleNamespace(degree_minutes=-200.0, indoor_temp=21.0)
TANK = 40.0
TANK_TARGET = 50.0
# calculate_decision's sixth argument, temp_lux_active: hot water is being heated. It follows the
# pump's reading, the prices, the forecast, the month's peak and the power now.
HOT_WATER_ACTIVE_ARGUMENT = 5
# As the pump's menu leaves it (2, read by an S-series owner) and as an S1255 owner's slider (127)
SET_ON_THE_PUMP = ["2.0", "127.0"]


def _reads(value: int) -> str:
    """The state nibe_heatpump's number shows for a register value."""
    return str(float(value))


@pytest.fixture
async def writes(hass) -> list[float]:
    """The pump's register behind the number entity: it holds what was last written to it."""
    written: list[float] = []

    async def set_value(call) -> None:
        written.append(call.data["value"])
        hass.states.async_set(call.data["entity_id"], _reads(call.data["value"]))

    assert await async_setup_component(hass, "homeassistant", {})
    hass.services.async_register("number", "set_value", set_value)
    hass.states.async_set(MORE_HOT_WATER, _reads(NIBE_MORE_HOT_WATER_OFF))
    return written


@pytest.fixture
async def coordinator(hass, writes):
    """The coordinator as setup builds it, with More hot water as its boost entity."""
    entry = MockConfigEntry(
        domain=DOMAIN, data={CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER}, options={}
    )
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    coordinator.nibe.get_current_state = AsyncMock(return_value=A_SAFE_HOUSE)
    coordinator.data = {}
    hass.data[DOMAIN] = {entry.entry_id: coordinator}
    await _async_register_services(hass)
    _service_last_called.clear()
    yield coordinator
    await coordinator.async_shutdown()
    _service_last_called.clear()


def _decision(should_heat: bool) -> SimpleNamespace:
    return SimpleNamespace(
        should_heat=should_heat,
        abort_conditions=[],
        priority_reason="CHEAP" if should_heat else "TANK_OK",
        target_temp=TANK_TARGET,
        for_safety=False,
        for_schedule=False,
    )


async def test_boost_dhw_starts_more_hot_water_and_ends_it_when_the_time_is_up(
    hass, coordinator, writes
):
    with patch.object(coordinator, "async_request_refresh", AsyncMock()):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_BOOST_DHW,
            {ATTR_DURATION: DHW_BOOST_MIN_DURATION_MINUTES},
            blocking=True,
        )

    assert writes == [
        NIBE_MORE_HOT_WATER_ON
    ], f"boost_dhw reported a boost started and wrote {writes} to More hot water"

    await coordinator._end_user_dhw_boost_when_due(
        A_SAFE_HOUSE, dt_util.utcnow() + timedelta(minutes=DHW_BOOST_MIN_DURATION_MINUTES + 1)
    )

    assert writes == [
        NIBE_MORE_HOT_WATER_ON,
        NIBE_MORE_HOT_WATER_OFF,
    ], f"the boost was not ended when its time was up: More hot water was written {writes}"
    assert (coordinator._lux_boost_is_ours, coordinator._service_boost_until) == (False, None)


async def test_the_optimiser_starts_more_hot_water_and_stops_it(coordinator, writes):
    await coordinator._apply_dhw_control(_decision(should_heat=True), TANK, NOW)

    assert writes == [
        NIBE_MORE_HOT_WATER_ON
    ], f"hot water was due and More hot water was written {writes}"

    after_its_minimum_run = NOW + timedelta(minutes=DHW_MIN_RUN_MINUTES)
    await coordinator._apply_dhw_control(
        _decision(should_heat=False), TANK_TARGET, after_its_minimum_run
    )

    assert writes == [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF], (
        f"the tank reached its target and the boost EffektGuard started was left running: More "
        f"hot water was written {writes}"
    )


async def test_our_more_hot_water_does_not_outlive_an_unload(coordinator, writes):
    assert await coordinator._set_temporary_lux(True)

    await coordinator.async_shutdown()

    assert writes == [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF], (
        f"EffektGuard unloaded with its own boost running and wrote {writes}: nothing is left to "
        f"stop it before the pump's own time limit"
    )


async def test_our_more_hot_water_is_stopped_when_the_pump_cannot_be_read(coordinator, writes):
    """Nothing supervises the boost then, and it would run to the pump's own time limit."""
    assert await coordinator._set_temporary_lux(True)

    await coordinator._hot_water_without_a_reading()

    assert writes == [NIBE_MORE_HOT_WATER_ON, NIBE_MORE_HOT_WATER_OFF], (
        f"the pump could not be read with EffektGuard's own boost running, and More hot water was "
        f"written {writes}"
    )


@pytest.mark.parametrize(
    ("value", "hot_water_runs"),
    [(NIBE_MORE_HOT_WATER_ON, True), (NIBE_MORE_HOT_WATER_OFF, False)],
    ids=["running", "off"],
)
async def test_the_heating_side_knows_while_more_hot_water_runs(value, hot_water_runs):
    """The engine is told: a supply temperature read during a tank charge is not the heating's."""
    hass = create_mock_hass()
    hass.states.get = MagicMock(
        side_effect=lambda entity_id: (
            SimpleNamespace(state=_reads(value)) if entity_id == MORE_HOT_WATER else None
        )
    )
    reading = SimpleNamespace(
        indoor_temp=21.0,
        outdoor_temp=0.0,
        flow_temp=35.0,
        degree_minutes=-100.0,
        compressor_hz=None,
        compressor_hz_max=None,
        is_hot_water=False,
        timestamp=NOW,
        dhw_top_temp=None,
        phase1_current=None,
        phase2_current=None,
        phase3_current=None,
        power_kw=None,
        current_offset=0.0,
    )
    engine = MagicMock()
    engine.calculate_decision = MagicMock(
        return_value=OptimizationDecision(offset=0.0, reasoning="test", layers=[])
    )
    effect = MagicMock(async_save=AsyncMock())
    effect.get_monthly_peak_summary.return_value = {"count": 0, "highest": 0.0}
    coordinator = EffektGuardCoordinator(
        hass=hass,
        nibe_adapter=MagicMock(
            get_current_state=AsyncMock(return_value=reading),
            is_enhanced_ventilation_active=AsyncMock(return_value=False),
        ),
        gespot_adapter=MagicMock(get_prices=AsyncMock(return_value=None)),
        weather_adapter=MagicMock(get_forecast=AsyncMock(return_value=None)),
        decision_engine=engine,
        effect_manager=effect,
        entry=MagicMock(
            data={"enable_optimization": True, CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER},
            options={},
        ),
    )
    coordinator._update_peak_tracking = AsyncMock()
    coordinator._record_learning_observations = AsyncMock()
    coordinator._schedule_aligned_refresh = MagicMock()

    await coordinator._drive_the_pump()

    hot_water_active = engine.calculate_decision.call_args.args[HOT_WATER_ACTIVE_ARGUMENT]
    assert hot_water_active is hot_water_runs, (
        f"More hot water read {_reads(value)} and the engine was told hot water is active: "
        f"{hot_water_active}"
    )


@pytest.mark.parametrize("reading", SET_ON_THE_PUMP)
async def test_more_hot_water_the_household_set_on_the_pump_is_left_alone(
    hass, coordinator, writes, reading
):
    hass.states.async_set(MORE_HOT_WATER, reading)

    await coordinator._apply_dhw_control(_decision(should_heat=True), TANK, NOW)
    await coordinator._apply_dhw_control(_decision(should_heat=False), TANK_TARGET, NOW)
    await coordinator.async_shutdown()

    assert writes == [], (
        f"More hot water read {reading}, set on the pump by the household, and EffektGuard wrote "
        f"{writes} over it"
    )


@pytest.mark.parametrize(
    ("reading", "still_claimed", "written"),
    [
        (_reads(NIBE_MORE_HOT_WATER_OFF), False, []),
        (SET_ON_THE_PUMP[0], False, [NIBE_MORE_HOT_WATER_OFF]),
        (STATE_UNKNOWN, True, []),
    ],
    ids=["ended on the pump", "still running", "no reading"],
)
async def test_a_boost_whose_time_is_up_is_ended_only_while_it_reads_as_running(
    hass, coordinator, writes, reading, still_claimed, written
):
    """Off on the pump ends the claim, a running boost is stopped, no reading decides nothing."""
    assert await coordinator._set_temporary_lux(True)
    writes.clear()
    coordinator._service_boost_until = dt_util.utcnow() - timedelta(minutes=1)
    hass.states.async_set(MORE_HOT_WATER, reading)
    await hass.async_block_till_done()

    await coordinator._end_user_dhw_boost_when_due(A_SAFE_HOUSE, dt_util.utcnow())

    assert (coordinator._service_boost_until is not None, writes) == (still_claimed, written), (
        f"More hot water read {reading} when the boost's time was up: window still held "
        f"{coordinator._service_boost_until is not None}, written {writes}"
    )


async def test_more_hot_water_set_again_on_the_pump_between_two_cycles_is_the_households(
    hass, writes
):
    """The watch on the entity ends EffektGuard's claim when the number goes to 0."""
    entry = MockConfigEntry(
        domain=DOMAIN, data={CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER}, options={}
    )
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    coordinator.async_config_entry_first_refresh = AsyncMock()
    with (
        patch(
            "custom_components.effektguard._create_coordinator",
            AsyncMock(return_value=coordinator),
        ),
        patch("custom_components.effektguard._async_register_services", AsyncMock()),
        patch.object(hass.config_entries, "async_forward_entry_setups", AsyncMock()),
    ):
        assert await async_setup_entry(hass, entry)
    assert await coordinator._set_temporary_lux(True)
    writes.clear()

    hass.states.async_set(MORE_HOT_WATER, _reads(NIBE_MORE_HOT_WATER_OFF))
    await hass.async_block_till_done()
    hass.states.async_set(MORE_HOT_WATER, SET_ON_THE_PUMP[0])
    await hass.async_block_till_done()
    await coordinator.async_shutdown()

    assert (
        writes == []
    ), f"the household's More hot water was written {writes} as EffektGuard's own boost"


async def _setup_suggests(hass, entities: dict[str, str]) -> str | None:
    """The boost entity the setup form suggests; each entity maps to the integration it is of."""
    registry = er.async_get(hass)
    for entity_id, platform in entities.items():
        domain, object_id = entity_id.split(".")
        registry.async_get_or_create(domain, platform, object_id, suggested_object_id=object_id)
        hass.states.async_set(entity_id, _reads(NIBE_MORE_HOT_WATER_OFF))
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    flow._data = {}

    form = await flow.async_step_optional_sensors()

    for field in form["data_schema"].schema:
        if field == CONF_NIBE_TEMP_LUX_ENTITY:
            return (field.description or {}).get("suggested_value")
    raise AssertionError("the setup form has no hot-water boost field")


@pytest.mark.parametrize(
    ("entities", "suggested"),
    [
        ({MORE_HOT_WATER: NIBE_HEATPUMP_PLATFORM, MINUTES: NIBE_HEATPUMP_PLATFORM}, MORE_HOT_WATER),
        ({MORE_HOT_WATER: NIBE_HEATPUMP_PLATFORM, LUX_SWITCH: "myuplink"}, LUX_SWITCH),
        ({MINUTES: NIBE_HEATPUMP_PLATFORM}, None),
    ],
    ids=["an S-series", "a lux switch comes first", "its minutes are not the boost"],
)
async def test_setup_finds_more_hot_water(hass, entities, suggested):
    found = await _setup_suggests(hass, entities)

    assert (
        found == suggested
    ), f"setup suggested {found} as the hot-water boost among {sorted(entities)}"


async def test_setup_takes_more_hot_water_as_the_boost_entity_and_no_other_number(hass):
    """Its minutes stand next to it in the list, and a 1 or a 0 written there changes a setting."""
    for entity_id in (MORE_HOT_WATER, MINUTES):
        hass.states.async_set(entity_id, _reads(NIBE_MORE_HOT_WATER_OFF))
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    flow._data = {}

    form = await flow.async_step_optional_sensors()

    form["data_schema"]({CONF_NIBE_TEMP_LUX_ENTITY: MORE_HOT_WATER})
    with pytest.raises(vol.Invalid):
        form["data_schema"]({CONF_NIBE_TEMP_LUX_ENTITY: MINUTES})


async def test_a_number_that_is_not_more_hot_water_is_never_written(hass, writes):
    """A setup made some other way: the boost entity is a number, but not the pump's boost."""
    hass.states.async_set(MINUTES, _reads(NIBE_MORE_HOT_WATER_OFF))
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_NIBE_TEMP_LUX_ENTITY: MINUTES}, options={})
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    coordinator.data = {}

    await coordinator._set_temporary_lux(True)
    await coordinator._apply_dhw_control(_decision(should_heat=True), TANK, NOW)
    await coordinator.async_shutdown()

    assert writes == [], f"{MINUTES} is not the hot-water boost and was written {writes}"
