"""The owner sets the safety floor in the options: MIN_TEMP_LIMIT by default, down to
MIN_TEMP_LIMIT_LOWEST.

Every part that answers a cold room reads the same floor: the safety layer, the floor under a
user's own command, hot water, the thermostat's lowest target, and a change made while it runs.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components.climate import DOMAIN as CLIMATE_DOMAIN
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard.climate import EffektGuardClimate
from custom_components.effektguard.const import (
    CONF_MIN_TEMP_LIMIT,
    CONF_TARGET_INDOOR_TEMP,
    DEFAULT_TOLERANCE,
    DOMAIN,
    DM_THRESHOLD_IMMERSION_LIMIT,
    MAX_OFFSET,
    MIN_OFFSET,
    MIN_TEMP_LIMIT,
    MIN_TEMP_LIMIT_LOWEST,
)
from custom_components.effektguard.coordinator import EffektGuardCoordinator
from custom_components.effektguard.optimization.dhw_optimizer import IntelligentDHWScheduler
from custom_components.effektguard.utils.safety_floor import (
    lift_target_above_floor,
    safety_floor_of_entry,
)
from tests.unit.test_you_cannot_ask_for_a_temperature_the_system_will_fight import (
    _engine,
    _state,
)

# A floor between the lowest and the default, so neither end is what the test reads.
MIDDLE_FLOOR = 16.5
# A step finer than the BT50's 0.1 °C would not be a reading.
SENSOR_STEP = 0.1
HEALTHY_DM = -100.0


def _decide(engine, indoor: float):
    return engine.calculate_decision(
        nibe_state=_state(indoor),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=2.0,
    )


@pytest.mark.parametrize("floor", [MIN_TEMP_LIMIT_LOWEST, MIDDLE_FLOOR])
def test_the_safety_layer_fires_under_the_floor_the_owner_set(floor):
    engine = _engine(target=MIN_TEMP_LIMIT + 3.0, floor=floor)

    under = _decide(engine, floor - SENSOR_STEP)
    over = _decide(engine, floor + SENSOR_STEP)

    assert under.is_emergency and under.offset == MAX_OFFSET
    assert not over.is_emergency, (
        f"The owner set the safety floor to {floor} °C and the room at {floor + SENSOR_STEP} °C "
        f"is still treated as an emergency: the default {MIN_TEMP_LIMIT} °C is still in force."
    )


def test_a_command_may_hold_the_room_down_to_the_floor_the_owner_set():
    """force_offset(-10) in a room under the default floor, but over the one the owner set."""
    engine = _engine(target=MIN_TEMP_LIMIT + 3.0, floor=MIN_TEMP_LIMIT_LOWEST)
    engine.set_manual_override(MIN_OFFSET, duration_minutes=60)

    assert _decide(engine, MIN_TEMP_LIMIT - 1.0).offset == MIN_OFFSET
    assert _decide(engine, MIN_TEMP_LIMIT_LOWEST - SENSOR_STEP).offset == MAX_OFFSET


def test_hot_water_waits_only_under_the_floor_the_owner_set():
    assert DM_THRESHOLD_IMMERSION_LIMIT < HEALTHY_DM, "precondition: degree minutes are healthy"
    dhw = IntelligentDHWScheduler(min_temp_limit=MIN_TEMP_LIMIT_LOWEST)

    assert dhw.hot_water_unsafe_reason(HEALTHY_DM, MIN_TEMP_LIMIT - 1.0) is None
    assert dhw.hot_water_unsafe_reason(HEALTHY_DM, MIN_TEMP_LIMIT_LOWEST - SENSOR_STEP)


@pytest.mark.parametrize(
    ("indoor", "aborts"),
    [(MIN_TEMP_LIMIT - 1.0, False), (MIN_TEMP_LIMIT_LOWEST - SENSOR_STEP, True)],
)
def test_a_scheduled_hot_water_cycle_stops_only_under_the_floor_the_owner_set(indoor, aborts):
    dhw = IntelligentDHWScheduler(min_temp_limit=MIN_TEMP_LIMIT_LOWEST)

    should_abort, reason = dhw.check_abort_conditions(
        dhw.scheduled_dhw_abort_conditions(),
        thermal_debt=HEALTHY_DM,
        indoor_temp=indoor,
        target_indoor=MIN_TEMP_LIMIT,
    )

    assert should_abort == aborts, reason


@pytest.mark.parametrize(
    ("stored", "held"),
    [
        (5.0, MIN_TEMP_LIMIT_LOWEST),
        (MIN_TEMP_LIMIT + 5.0, MIN_TEMP_LIMIT),
        ("eighteen", MIN_TEMP_LIMIT),
        (float("nan"), MIN_TEMP_LIMIT),
    ],
)
def test_a_stored_floor_outside_the_range_is_held_to_it(stored, held):
    """A hand-edited entry cannot gut the floor."""
    assert _engine(target=MIN_TEMP_LIMIT + 3.0, floor=stored).min_temp_limit == held


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "after"),
    [(MIN_TEMP_LIMIT, MIN_TEMP_LIMIT_LOWEST), (MIN_TEMP_LIMIT_LOWEST, MIN_TEMP_LIMIT)],
)
async def test_a_changed_floor_applies_while_it_runs(before, after):
    """Lowered, the stored target under the old floor comes back; raised, it is held again."""
    wanted = MIN_TEMP_LIMIT_LOWEST + 1.0
    engine = _engine(target=wanted, floor=before)
    coordinator = SimpleNamespace(
        engine=engine, dhw_optimizer=IntelligentDHWScheduler(), airflow_optimizer=None
    )
    update = EffektGuardCoordinator.async_update_config.__get__(coordinator)

    await update({CONF_TARGET_INDOOR_TEMP: wanted, CONF_MIN_TEMP_LIMIT: after})

    assert engine.min_temp_limit == after
    assert coordinator.dhw_optimizer.min_temp_limit == after
    assert engine.target_temp == max(wanted, after + DEFAULT_TOLERANCE)


async def test_the_thermostat_accepts_a_target_just_over_the_floor_the_owner_set(hass):
    """Through Home Assistant's own service, which checks the target against min_temp."""
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={CONF_MIN_TEMP_LIMIT: MIDDLE_FLOOR})
    entry.add_to_hass(hass)
    coordinator = EffektGuardCoordinator(
        hass, MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), entry
    )
    assert coordinator.dhw_optimizer.min_temp_limit == MIDDLE_FLOOR
    coordinator.async_update_config = AsyncMock()
    assert await async_setup_component(hass, CLIMATE_DOMAIN, {})
    thermostat = EffektGuardClimate(coordinator, entry)
    await hass.data[CLIMATE_DOMAIN].async_add_entities([thermostat])
    lowest = MIDDLE_FLOOR + DEFAULT_TOLERANCE

    assert hass.states.get(thermostat.entity_id).attributes["min_temp"] == lowest
    await hass.services.async_call(
        CLIMATE_DOMAIN,
        "set_temperature",
        {"entity_id": thermostat.entity_id, "temperature": lowest},
        blocking=True,
    )

    assert entry.options[CONF_TARGET_INDOOR_TEMP] == lowest


@pytest.mark.parametrize(
    ("stored", "shown"),
    [(MIN_TEMP_LIMIT_LOWEST + 1.0, MIN_TEMP_LIMIT + DEFAULT_TOLERANCE), (21.0, 21.0)],
)
async def test_a_raised_floor_lifts_the_stored_target_when_the_options_are_saved(
    hass, enable_custom_integrations, stored, shown
):
    """The engine holds a target under a raised floor up; the stored one has to follow it.

    Left behind, the thermostat would show a target the house is not aiming for, and every reload
    would log it as one that cannot be held.
    """
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={},
        options={CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT_LOWEST, CONF_TARGET_INDOOR_TEMP: stored},
    )
    entry.add_to_hass(hass)

    flow = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        flow["flow_id"],
        {
            "optimization_settings": {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT},
            "building_characteristics": {},
            "domestic_hot_water": {},
            "airflow_optimization": {},
        },
    )

    assert entry.options[CONF_MIN_TEMP_LIMIT] == MIN_TEMP_LIMIT
    assert entry.options[CONF_TARGET_INDOOR_TEMP] == shown


def test_a_stored_target_only_in_the_data_is_lifted_into_the_options():
    """A target from before the options held it is still lifted, and the data is left alone."""
    options = {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT}
    data = {CONF_TARGET_INDOOR_TEMP: MIN_TEMP_LIMIT_LOWEST + 1.0}

    lift_target_above_floor(options, data)

    assert options[CONF_TARGET_INDOOR_TEMP] == MIN_TEMP_LIMIT + DEFAULT_TOLERANCE
    assert data[CONF_TARGET_INDOOR_TEMP] == MIN_TEMP_LIMIT_LOWEST + 1.0


def test_no_stored_target_stays_no_stored_target():
    """The default target is well above any floor: nothing is written."""
    options = {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT}

    lift_target_above_floor(options, {})

    assert CONF_TARGET_INDOOR_TEMP not in options


@pytest.mark.parametrize(
    ("data", "floor"),
    [({}, MIN_TEMP_LIMIT_LOWEST), ({CONF_MIN_TEMP_LIMIT: MIDDLE_FLOOR}, MIDDLE_FLOOR)],
)
def test_hot_water_and_the_thermostat_read_the_floor_where_the_engine_does(data, floor):
    """Options first, then data - the order the engine's merged config gives."""
    options = {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT_LOWEST} if not data else {}
    entry = SimpleNamespace(data=data, options=options)

    assert safety_floor_of_entry(entry) == floor


async def test_the_thermostat_never_shows_a_target_under_its_own_minimum(hass):
    """A target stored under the floor - a hand edit, an old entry - shows as the one held."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={},
        options={CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT, CONF_TARGET_INDOOR_TEMP: MIDDLE_FLOOR},
    )
    thermostat = EffektGuardClimate(MagicMock(), entry)

    assert thermostat.native_target_temperature == thermostat.min_temp
