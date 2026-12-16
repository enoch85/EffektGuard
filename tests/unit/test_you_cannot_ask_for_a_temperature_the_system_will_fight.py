"""The thermostat must not offer a setpoint the safety layer will fight.

The safety floor (MIN_TEMP_LIMIT, 18.0 °C, unless the owner sets it lower in the options) is the
absolute floor: below it the safety layer fires MAX_OFFSET as an emergency. A settable minimum below
the floor produces a limit cycle - above the floor the comfort layer reads an overshoot and cuts to
MIN_OFFSET, below it safety commands MAX_OFFSET, and every safety boost is is_emergency=True so it
bypasses the volatility blocker.

The lowest target is one default tolerance above the safety floor, on the thermostat and in the
engine, which clamps any stored target below it up to it - stored options, migration or a
hand-edited entry alike.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

import pytest

from custom_components.effektguard.adapters.nibe_adapter import NibeState
from custom_components.effektguard.climate import EffektGuardClimate
from custom_components.effektguard.const import (
    CONF_MIN_TEMP_LIMIT,
    DEFAULT_TOLERANCE,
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


def _engine(target: float, floor: float = MIN_TEMP_LIMIT) -> DecisionEngine:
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
            CONF_MIN_TEMP_LIMIT: floor,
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


@pytest.mark.parametrize("floor", [MIN_TEMP_LIMIT_LOWEST, 16.5, MIN_TEMP_LIMIT])
def test_the_thermostat_does_not_offer_a_setpoint_below_the_safety_floor(floor):
    """The thermostat and the engine must agree on the lowest target, clear of the safety floor."""
    entry = MagicMock()
    entry.entry_id = "entry_1"
    entry.data = {}
    entry.options = {CONF_MIN_TEMP_LIMIT: floor}
    offered = EffektGuardClimate(MagicMock(), entry).min_temp
    held = _engine(target=floor - 3.0, floor=floor).target_temp

    # The invariant, not a constant's name: the lowest target must sit far enough above the safety
    # floor that the comfort band around it clears the floor entirely.
    assert offered >= floor + DEFAULT_TOLERANCE, (
        f"With the safety floor at {floor} °C the thermostat offers {offered} °C, which does not "
        f"clear it by a tolerance ({DEFAULT_TOLERANCE} °C). A target sitting AT the floor puts the "
        f"lower half of its own comfort band inside the emergency zone: ordinary control noise then "
        f"trips a full MAX_OFFSET boost that bypasses the volatility blocker."
    )
    assert held == offered, (
        f"With the safety floor at {floor} °C the thermostat offers {offered} °C as the lowest "
        f"target and the engine holds {held} °C. Two answers to one question."
    )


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


@pytest.mark.parametrize("floor", [MIN_TEMP_LIMIT_LOWEST, MIN_TEMP_LIMIT])
def test_the_house_is_not_driven_between_the_two_extremes(floor):
    """The limit cycle, in one assertion, exercised against a stored target 3 °C under the floor.

    With a 15 °C target and the floor at 18 °C the comfort layer read 19.0 °C as an overshoot and
    cut to MIN_OFFSET while safety read 17.9 °C as an emergency and commanded MAX_OFFSET. HA keeps
    the stored value across the upgrade, so the ENGINE must clamp the target - not just the slider -
    to protect existing owners. The same holds at a floor the owner set lower.
    """
    engine = _engine(target=floor - 3.0, floor=floor)

    hot = engine.calculate_decision(
        nibe_state=_state(floor + 1.0),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=2.0,
    )
    cold = engine.calculate_decision(
        nibe_state=_state(floor - 0.1),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=2.0,
    )

    # The defect is the COMFORT end, not the span: safety legitimately commands +10 below the floor,
    # so a span measured from a quiet baseline is ~10 whether healthy or not. Assert the thing that
    # broke: the engine must not slam the heat off in a house its own safety layer is about to call
    # cold.
    assert cold.is_emergency, f"precondition: {floor - 0.1} °C is below the safety floor"
    assert hot.offset > MIN_OFFSET / 2, (
        f"With the floor at {floor} °C, a stored target of {floor - 3.0} °C and the house at "
        f"{floor + 1.0} °C, the engine commands {hot.offset:+.2f} - it reads the house as badly "
        f"overheated and slams the heat off. At {floor - 0.1} °C it commands {cold.offset:+.2f}: "
        f"the safety layer calls the same house an emergency. A target the safety layer will fight "
        f"is not a target."
    )
