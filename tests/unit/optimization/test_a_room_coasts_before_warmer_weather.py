"""A heating-only house must stop adding heat before a forecast warm afternoon."""

from dataclasses import replace
from datetime import timedelta

import pytest

from custom_components.effektguard.const import (
    MIN_OFFSET,
    MIN_TEMP_LIMIT,
    MIN_TEMP_LIMIT_LOWEST,
    SAFETY_EMERGENCY_OFFSET,
    WARM_WEATHER_COAST_SAFETY_MARGIN,
)
from custom_components.effektguard.utils.safety_floor import lowest_target_for
from tests.unit.optimization.test_a_warm_room_waits_for_cheaper_hours import (
    NOW,
    _engine,
    _state,
    _weather,
)


def _inputs():
    engine = _engine(target=22.0)
    state = replace(_state(21.9), outdoor_temp=12.0)
    # The room is one BT50 step above balanced mode's floor, before the afternoon warms.
    weather = _weather([12.0] * 6 + [20.0] * 18)
    return engine, state, weather


def _decide(engine, state, weather):
    return engine.calculate_decision(state, None, weather, 0.0, 0.0)


@pytest.mark.parametrize("mode,room", [("balanced", 21.9), ("comfort", 22.1), ("savings", 21.5)])
def test_a_room_above_its_mode_floor_coasts_without_needing_an_expensive_price(freezer, mode, room):
    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    engine.config["optimization_mode"] = mode
    engine.update_mode_config()
    state = replace(state, indoor_temp=room)
    assert engine.predictor is None, "weather coasting does not need learned room history"
    decision = _decide(engine, state, weather)
    assert decision.offset == MIN_OFFSET, decision.reasoning


@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "concrete_floor_heating",
        "timber_floor_heating",
        "sensor_missing",
        "at_floor",
        "comfort_floor",
        "savings_floor",
        "cool_day",
        "missing",
        "past",
        "gap",
        "short",
        "naive",
    ],
)
def test_coasting_requires_a_measured_warm_room_and_complete_future_weather(freezer, case):
    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    if case == "disabled":
        engine.config["enable_weather_prediction"] = False
    elif case in ("concrete_floor_heating", "timber_floor_heating"):
        kind = "concrete_ufh" if case == "concrete_floor_heating" else "timber_ufh"
        engine = type(engine)(
            engine.price,
            engine.effect,
            engine.thermal,
            engine.config | {"heating_type": kind},
            heat_pump_model=engine.heat_pump_model,
        )
    elif case == "sensor_missing":
        state = replace(state, indoor_temp_valid=False)
    elif case in ("at_floor", "comfort_floor", "savings_floor"):
        mode, room = {
            "at_floor": ("balanced", 21.8),
            "comfort_floor": ("comfort", 22.0),
            "savings_floor": ("savings", 21.0),
        }[case]
        engine.config["optimization_mode"] = mode
        engine.update_mode_config()
        state = replace(state, indoor_temp=room)
    elif case == "cool_day":
        weather = _weather([12.0] * 24)
    elif case == "missing":
        weather = None
    elif case == "past":
        weather.forecast_hours = [
            replace(h, datetime=h.datetime - timedelta(days=2)) for h in weather.forecast_hours
        ]
    elif case == "gap":
        del weather.forecast_hours[8]
    elif case == "short":
        weather.forecast_hours = weather.forecast_hours[:12]
    elif case == "naive":
        weather.forecast_hours = [
            replace(h, datetime=h.datetime.replace(tzinfo=None)) for h in weather.forecast_hours
        ]
    assert _decide(engine, state, weather).offset > MIN_OFFSET


@pytest.mark.parametrize("case", ["manual", "cold_room", "safety_at_savings_floor", "emergency"])
def test_warm_weather_does_not_override_existing_control_guards(freezer, case):
    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    if case == "manual":
        engine.set_manual_override(1.0)
    elif case == "cold_room":
        state = replace(state, indoor_temp=17.0)
    elif case == "safety_at_savings_floor":
        engine.target_temp = lowest_target_for(MIN_TEMP_LIMIT)
        engine.config["optimization_mode"] = "savings"
        engine.update_mode_config()
        state = replace(state, indoor_temp=MIN_TEMP_LIMIT - 0.1)
    elif case == "emergency":
        state = replace(state, degree_minutes=-1600.0)
    decision = _decide(engine, state, weather)
    if case == "manual":
        assert decision.offset == 1.0
    elif case in ("cold_room", "safety_at_savings_floor"):
        assert decision.offset == SAFETY_EMERGENCY_OFFSET
    else:
        control, _, _ = _inputs()
        control.config["enable_weather_prediction"] = False
        assert decision.offset == _decide(control, state, weather).offset


@pytest.mark.parametrize("room,coasts", [(18.6, False), (18.7, True)])
def test_a_low_target_coasts_only_well_above_the_hard_floor(freezer, room, coasts):
    """Savings at 18.5 keeps 17.5, under MIN_TEMP_LIMIT: the room's own floor is no margin there."""
    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    engine.target_temp = 18.5
    engine.config["optimization_mode"] = "savings"
    engine.update_mode_config()

    decision = _decide(engine, replace(state, indoor_temp=room), weather)

    assert (decision.offset == MIN_OFFSET) == coasts, decision.reasoning


@pytest.mark.parametrize(
    "margin,coasts",
    [(WARM_WEATHER_COAST_SAFETY_MARGIN - 0.1, False), (WARM_WEATHER_COAST_SAFETY_MARGIN, True)],
)
def test_the_margin_is_kept_above_the_floor_the_owner_set(freezer, margin, coasts):
    """The same margin, over a safety floor set lower in the options."""
    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    engine.min_temp_limit = MIN_TEMP_LIMIT_LOWEST
    engine.target_temp = lowest_target_for(MIN_TEMP_LIMIT_LOWEST)
    engine.config["optimization_mode"] = "savings"
    engine.update_mode_config()
    room = round(MIN_TEMP_LIMIT_LOWEST + margin, 1)

    decision = _decide(engine, replace(state, indoor_temp=room), weather)

    assert (decision.offset == MIN_OFFSET) == coasts, decision.reasoning


def test_savings_does_not_coast_more_than_half_a_degree_under_its_target(freezer):
    """Savings keeps 21.0 at a target of 22: a coast that deep has no heat in hand for a miss."""
    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    engine.config["optimization_mode"] = "savings"
    engine.update_mode_config()

    # 21.5 coasts (the Savings row of the first test); one sensor step lower does not.
    decision = _decide(engine, replace(state, indoor_temp=21.4), weather)

    assert decision.offset != MIN_OFFSET, decision.reasoning


@pytest.mark.parametrize("tier", ["T1", "T2", "T3", "EMERGENCY"])
def test_a_recovery_proposal_cannot_be_replaced_by_warm_weather(freezer, monkeypatch, tier):
    from custom_components.effektguard.optimization.thermal_layer import EmergencyLayerDecision

    freezer.move_to(NOW)
    engine, state, weather = _inputs()
    recovery = EmergencyLayerDecision("Thermal Debt", 1.5, 0.9, "Recovery", tier=tier)
    monkeypatch.setattr(engine.emergency_layer, "evaluate_layer", lambda **_: recovery)
    offset = _decide(engine, state, weather).offset
    if tier == "EMERGENCY":
        assert offset >= 0.0
    else:
        assert offset > 0.0
