"""The thermostat must not offer a setpoint the safety layer will fight.

The safety floor (18 °C unless the owner lowers it) is absolute: below it the safety layer fires
MAX_OFFSET as an emergency. A settable minimum below the floor produces a limit cycle - above the
floor the comfort layer reads an overshoot and cuts to MIN_OFFSET, below it safety commands
MAX_OFFSET, and every safety boost is is_emergency=True so it bypasses the volatility blocker.

The lowest target is one default tolerance above that floor, and the engine clamps any stored target
below it up to it - stored options, migration or a hand-edited entry alike.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.data_entry_flow import InvalidData
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator, async_reload_entry
from custom_components.effektguard.adapters.base import PumpState
from custom_components.effektguard.climate import EffektGuardClimate
from custom_components.effektguard.const import (
    CONF_AWAY,
    CONF_MIN_TEMP_LIMIT,
    DEFAULT_INDOOR_TEMP,
    DEFAULT_TOLERANCE,
    DHW_TREND_RATE_THRESHOLD,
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
        thermal_model=ThermalModel(0.7),
        config={
            "target_indoor_temp": target,
            "tolerance": 0.5,
            "optimization_mode": "balanced",
            "latitude": 59.33,
            "heating_type": "radiator",
            "heat_loss_coefficient": 150.0,
            "thermal_mass": 0.7,
        },
        heat_pump_model=NibeF750Profile(),
    )


def _state(indoor: float) -> PumpState:
    return PumpState(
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


async def _submit_form(hass, entry, **changed) -> None:
    """The gear icon: the form as Home Assistant serves and checks it."""
    form = await hass.config_entries.options.async_init(entry.entry_id)
    sections = {str(section): {} for section in form["data_schema"].schema}
    sections["optimization_settings"] = changed
    await hass.config_entries.options.async_configure(form["flow_id"], sections)
    await hass.async_block_till_done()


@pytest.mark.parametrize(
    "chosen,floor", [(MIN_TEMP_LIMIT_LOWEST, MIN_TEMP_LIMIT_LOWEST), (16.24, 16.2)]
)
async def test_the_floor_the_owner_sets_is_everyones_floor(
    hass, enable_custom_integrations, chosen, floor
):
    """The thermostat, the engine and hot water share one floor as it moves, and from setup."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    hass.data[DOMAIN] = {entry.entry_id: coordinator}
    entry.add_update_listener(async_reload_entry)
    thermostat = EffektGuardClimate(coordinator, entry)
    thermostat.hass, thermostat.async_write_ha_state = hass, MagicMock()

    async def everyone_holds(target: float, floor: float) -> None:
        assert entry.options[CONF_MIN_TEMP_LIMIT] == floor
        assert thermostat.min_temp == floor + DEFAULT_TOLERANCE
        assert thermostat.native_target_temperature == target
        for running in (coordinator, await _create_coordinator(hass, entry)):
            engine, hot_water = running.engine, running.dhw_optimizer
            assert engine.target_temp == target
            for room, cold in ((floor - 0.01, True), (floor, False)):
                state = _state(room)
                decision = engine.calculate_decision(state, None, None, 0.0, state.power_kw)
                assert decision.is_emergency == cold
                dm, stops = state.degree_minutes, hot_water.scheduled_dhw_abort_conditions()
                assert (hot_water.hot_water_unsafe_reason(dm, room) is not None) == cold
                assert hot_water.check_abort_conditions(stops, dm, room, target)[0] == cold

    await _submit_form(hass, entry)  # saved untouched
    await everyone_holds(DEFAULT_INDOOR_TEMP, MIN_TEMP_LIMIT)

    await _submit_form(hass, entry, min_temp_limit=chosen)
    await everyone_holds(DEFAULT_INDOOR_TEMP, floor)

    target = 17.0  # only a lowered floor allows it
    await thermostat.async_set_temperature(temperature=target)
    await hass.async_block_till_done()
    await everyone_holds(target, floor)

    await _submit_form(hass, entry, min_temp_limit=MIN_TEMP_LIMIT)  # raised over the target
    await everyone_holds(MIN_TEMP_LIMIT + DEFAULT_TOLERANCE, MIN_TEMP_LIMIT)

    await _submit_form(hass, entry, min_temp_limit=chosen)  # and lowered: the target is back
    await _submit_form(hass, entry)  # another setting saved later
    await everyone_holds(target, floor)


async def test_hot_water_and_the_fan_aim_for_what_the_heating_holds(
    hass, enable_custom_integrations
):
    """AWAY at 21 °C asks for 18.0 and gets 18.5, the lowest target. They compared with 18.0."""
    entry = MockConfigEntry(domain=DOMAIN, options={CONF_AWAY: True})
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    coordinator._schedule_aligned_refresh = MagicMock()
    # Mild, with the compressor at work: a fan boost pays off for a room that is too cold
    state = replace(_state(18.1), outdoor_temp=8.0, compressor_hz=100, dhw_top_temp=45.0)
    coordinator.nibe.get_current_state = AsyncMock(return_value=state)
    trend = {"rate_per_hour": 0.0}
    coordinator.thermal_predictor.get_current_trend = lambda: trend

    data = await coordinator._async_update_data()
    assert data["airflow_decision"].should_enhance

    trend["rate_per_hour"] = DHW_TREND_RATE_THRESHOLD - 0.1
    data = await coordinator._async_update_data()
    assert data["dhw_planning"]["priority_reason"] == "INDOOR_COOLING_RAPIDLY"


@pytest.mark.parametrize("floor", [MIN_TEMP_LIMIT_LOWEST - 0.1, MIN_TEMP_LIMIT + 0.1])
async def test_the_form_refuses_a_floor_outside_its_range(hass, enable_custom_integrations, floor):
    """The engine trusts what is stored, so this is where a floor of 5 °C stops."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)

    with pytest.raises(InvalidData):
        await _submit_form(hass, entry, min_temp_limit=floor)

    assert CONF_MIN_TEMP_LIMIT not in entry.options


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
