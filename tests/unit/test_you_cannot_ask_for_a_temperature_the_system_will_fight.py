"""The thermostat must not offer a setpoint the safety layer will fight.

The safety floor (18 °C unless the owner lowers it) is absolute: below it the safety layer fires
MAX_OFFSET as an emergency. A settable minimum below the floor produces a limit cycle - above the
floor the comfort layer reads an overshoot and cuts to MIN_OFFSET, below it safety commands
MAX_OFFSET, and every safety boost is is_emergency=True so it bypasses the volatility blocker.

The lowest target is one default tolerance above that floor, and the engine clamps any stored target
below it up to it - stored options, migration or a hand-edited entry alike.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.nibe_adapter import NibeState
from custom_components.effektguard.climate import EffektGuardClimate
from custom_components.effektguard.const import (
    CONF_MIN_TEMP_LIMIT,
    CONF_TARGET_INDOOR_TEMP,
    DEFAULT_INDOOR_TEMP,
    DEFAULT_TOLERANCE,
    DOMAIN,
    MAX_OFFSET,
    MIN_OFFSET,
    MIN_TEMP_LIMIT,
    MIN_TEMP_LIMIT_LOWEST,
)
from custom_components.effektguard.models.nibe import NibeF750Profile
from custom_components.effektguard.optimization.decision_engine import DecisionEngine
from custom_components.effektguard.optimization.effect_layer import EffectManager
from custom_components.effektguard.optimization.price_layer import PriceAnalyzer
from custom_components.effektguard.optimization.thermal_layer import ThermalModel


def _engine(target: float) -> DecisionEngine:
    return DecisionEngine(
        price_analyzer=PriceAnalyzer(),
        effect_manager=EffectManager(MagicMock()),
        thermal_model=ThermalModel(0.7, 1.0),
        config={
            "target_indoor_temp": target,
            "tolerance": 0.5,
            "optimization_mode": "balanced",
            "latitude": 59.33,
            "heating_type": "radiator",
            "heat_loss_coefficient": 150.0,
            "thermal_mass": 0.7,
            "insulation_quality": 1.0,
        },
        heat_pump_model=NibeF750Profile(),
    )


def _state(indoor: float) -> NibeState:
    return NibeState(
        outdoor_temp=-5.0,
        indoor_temp=indoor,
        supply_temp=38.0,
        return_temp=33.0,
        degree_minutes=-100.0,
        current_offset=0.0,
        is_heating=True,
        is_hot_water=False,
        timestamp=datetime(2026, 1, 15, 12, 0),
        compressor_hz=50,
        power_kw=2.0,
    )


async def test_the_floor_the_owner_sets_is_everyones_floor(hass):
    """The thermostat, the engine and hot water stand on one floor, from setup and when it changes."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    room = 17.0  # between the lowest floor and the default one
    running = await _create_coordinator(hass, entry)

    async def seen_by(coordinator):
        engine, hot_water = coordinator.engine, coordinator.dhw_optimizer
        thermostat = EffektGuardClimate(coordinator, entry)
        thermostat.hass, thermostat.async_write_ha_state = hass, MagicMock()
        shown = thermostat.native_target_temperature
        await thermostat.async_set_temperature(temperature=0.0)
        return (
            thermostat.min_temp,
            entry.options[CONF_TARGET_INDOOR_TEMP],  # what asking for 0 °C stored
            shown,
            engine.target_temp,
            engine.calculate_decision(_state(room), None, None, 0.0, 2.0).is_emergency,
            hot_water.hot_water_unsafe_reason(-100.0, room) is not None,
            hot_water.scheduled_dhw_abort_conditions()[-1],
        )

    low = {CONF_TARGET_INDOOR_TEMP: 16.0}  # a target only a lowered floor allows
    for options, floor in (
        (low | {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT_LOWEST}, MIN_TEMP_LIMIT_LOWEST),
        ({}, MIN_TEMP_LIMIT),
        (low, MIN_TEMP_LIMIT),
        # What no form offers, but the storage can hold
        (low | {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT_LOWEST - 1}, MIN_TEMP_LIMIT_LOWEST),
        (low | {CONF_MIN_TEMP_LIMIT: MIN_TEMP_LIMIT + 1}, MIN_TEMP_LIMIT),
        (low | {CONF_MIN_TEMP_LIMIT: room + 0.04}, room),
    ):
        lowest = floor + DEFAULT_TOLERANCE
        held = max(options.get(CONF_TARGET_INDOOR_TEMP, DEFAULT_INDOOR_TEMP), lowest)
        cold = room < floor
        expected = (lowest, lowest, held, held, cold, cold, f"indoor_temp < {floor}")
        for changed in (True, False):
            hass.config_entries.async_update_entry(entry, options=options)
            if changed:
                await running.async_update_config(options)
            coordinator = running if changed else await _create_coordinator(hass, entry)
            assert await seen_by(coordinator) == expected, (options, changed)


@pytest.mark.parametrize("indoor", [17.9, 16.0, 15.0])
def test_a_setpoint_below_the_floor_is_answered_with_an_emergency(indoor):
    """Below the safety floor the engine commands MAX_OFFSET, whatever the stored target."""
    decision = _engine(target=15.0).calculate_decision(
        nibe_state=_state(indoor),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=2.0,
    )

    assert decision.is_emergency, f"precondition: {indoor} °C is below the safety floor"
    assert decision.offset == MAX_OFFSET, (
        f"With a target of 15 °C and the house at {indoor} °C, the engine commands "
        f"{decision.offset:+.2f} - maximum heat - against the user's own setpoint."
    )


def test_the_house_is_not_driven_between_the_two_extremes():
    """The limit cycle, in one assertion, exercised against a stored target of 15 °C.

    With a 15 °C target the comfort layer read 19.0 °C as an overshoot and cut to MIN_OFFSET while
    safety read 17.9 °C as an emergency and commanded MAX_OFFSET. HA keeps the stored value across
    the upgrade, so the ENGINE must clamp the target - not just the slider - to protect existing
    owners.
    """
    engine = _engine(target=15.0)

    hot = engine.calculate_decision(
        nibe_state=_state(19.0),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=2.0,
    )
    cold = engine.calculate_decision(
        nibe_state=_state(17.9),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=2.0,
    )

    # The defect is the COMFORT end, not the span: safety legitimately commands +10 below 18 °C, so a
    # span measured from a quiet baseline is ~10 whether healthy or not. Assert the thing that broke:
    # the engine must not slam the heat off in a house its own safety layer is about to call cold.
    assert hot.offset > MIN_OFFSET / 2, (
        f"With a stored target of 15 °C and the house at 19.0 °C, the engine commands "
        f"{hot.offset:+.2f} - it reads the house as badly overheated and slams the heat off. One "
        f"degree lower, at 17.9 °C, it commands {cold.offset:+.2f}: the safety layer calls the same "
        f"house an emergency. The pump is driven between the extremes for as long as the setpoint "
        f"stands. A target the safety layer will fight is not a target."
    )
