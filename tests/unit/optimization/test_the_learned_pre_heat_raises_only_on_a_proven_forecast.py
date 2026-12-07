"""The learned pre-heat raises only on a proven room forecast, and never lowers the layers' result."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from custom_components.effektguard.adapters.weather_adapter import WeatherData, WeatherForecastHour
from custom_components.effektguard.const import (
    DM_RECOVERY_TIERS,
    LAYER_WEIGHT_PREDICTION,
    LEARNING_CONFIDENCE_THRESHOLD,
)
from custom_components.effektguard.optimization.learning_types import RoomForecast
from custom_components.effektguard.optimization.prediction_layer import (
    PredictionLayerDecision,
    ThermalStatePredictor,
)
from custom_components.effektguard.optimization.thermal_layer import EmergencyLayerDecision
from custom_components.effektguard.utils.offset import integer_offset_for
from tests.unit.optimization.test_a_warm_room_waits_for_cheaper_hours import (
    NOW,
    TARGET,
    _engine,
    _state,
)

HOURS = 3  # half the six-hour horizon of a house with radiators
OUTDOOR = 0.0
# Proven: at offset 0 the room falls 1.5 C in three hours, and each held degree gives 0.5 C back.
FORECAST = RoomForecast(
    hours=HOURS,
    coefficients=(-1.5, 0.0, 0.0, 0.5),
    skill=0.9,
    max_error=0.2,
    room_range=(18.0, 24.0),
    outdoor_range=(-20.0, 10.0),
    offset_range=(-2.0, 5.0),
)
SHORT = 1.5 - FORECAST.max_error  # what the forecast's own largest miss does not explain
ABOVE_THE_REST = 8.0  # a raise above anything the other layers ask for in these tests


def _weather() -> WeatherData:
    hours = [WeatherForecastHour(NOW + timedelta(hours=h), OUTDOOR) for h in range(1, HOURS + 1)]
    return WeatherData(current_temp=OUTDOOR, forecast_hours=hours)


def _vote(forecast=FORECAST, room=TARGET, valid=True, saturated=False, weather=True):
    state = SimpleNamespace(indoor_temp=room, outdoor_temp=OUTDOOR, indoor_temp_valid=valid)
    model = SimpleNamespace(
        get_prediction_horizon=lambda: 2.0 * HOURS,
        forecast=lambda hours: forecast if hours == HOURS else None,
    )
    return ThermalStatePredictor().evaluate_layer(
        state, _weather() if weather else None, TARGET, model, saturated
    )


def test_a_proven_forecast_raises_by_what_its_own_error_does_not_explain(freezer):
    freezer.move_to(NOW)

    vote = _vote()

    assert (vote.offset, vote.weight) == (pytest.approx(SHORT / 0.5), LAYER_WEIGHT_PREDICTION)


def test_the_raise_stops_at_the_highest_offset_the_forecast_saw_held(freezer):
    freezer.move_to(NOW)

    assert _vote(replace(FORECAST, offset_range=(-2.0, 1.0))).offset == 1.0


@pytest.mark.parametrize(
    "silent",
    [
        {"forecast": None},
        {"forecast": replace(FORECAST, skill=LEARNING_CONFIDENCE_THRESHOLD - 0.01)},
        {"forecast": replace(FORECAST, max_error=1.0)},  # the shortfall is within its own miss
        {"forecast": replace(FORECAST, room_range=(21.5, 24.0))},  # a room it never saw
        {"forecast": replace(FORECAST, outdoor_range=(-20.0, -1.0))},  # weather it never saw
        {"forecast": replace(FORECAST, offset_range=(1.0, 5.0))},  # it never saw the curve held
        {"forecast": replace(FORECAST, offset_range=(-2.0, 0.0))},  # it never saw a raise held
        {"saturated": True},  # a compressor that is flat out has no more heat to give
        {"valid": False},  # no room sensor: the reading is a placeholder
        {"weather": False},
    ],
    ids=lambda case: next(iter(case)) + ":" + str(next(iter(case.values())))[-34:],
)
def test_it_stays_silent_without_the_evidence(freezer, silent):
    freezer.move_to(NOW)

    vote = _vote(**silent)

    assert (vote.offset, vote.weight) == (0.0, 0.0), vote.reason


def _decide(engine, learned: float | None, room: float, state=None):
    """The engine's decision with the learned layer asking for `learned`, or with it silent."""
    vote = PredictionLayerDecision("Learned Pre-heat", learned or 0.0, 0.0, "silent")
    if learned is not None:
        vote = replace(vote, weight=LAYER_WEIGHT_PREDICTION, reason="proven")
    told: dict = {}
    engine.predictor = SimpleNamespace(
        evaluate_layer=lambda **asked: told.update(asked) or vote,
        told=told,
        state_history=[],
        get_outdoor_trend=dict,
    )
    decision = engine.calculate_decision(state or _state(room), None, _weather(), 0.0, 0.0)
    return decision, next(layer for layer in decision.layers if layer.name == vote.name)


@pytest.mark.parametrize(("learned", "adds"), [(3.0, True), (0.1, False)])
def test_a_learned_raise_never_lowers_what_the_other_layers_ask_for(freezer, learned, adds):
    """A room half a degree under its floor: the other layers already raise."""
    freezer.move_to(NOW)
    room = TARGET - 0.7
    without, _ = _decide(_engine(), None, room)
    assert 0.1 < without.offset < 3.0, without.reasoning

    decision, layer = _decide(_engine(), learned, room)

    assert (layer.weight > 0.0) is adds, decision.reasoning
    if adds:
        assert decision.offset > without.offset
    else:
        assert decision.offset == without.offset
        assert integer_offset_for(decision.offset, 0) == integer_offset_for(without.offset, 0)


LADDER = {
    "thermal debt recovery": EmergencyLayerDecision(
        "Thermal Debt", 1.5, 0.9, "Recovery", tier=min(DM_RECOVERY_TIERS)
    ),
    # A raise made degree minutes fall faster: the register is held, and nothing raises it.
    "anti-windup": EmergencyLayerDecision(
        "Anti-windup Cooldown", -1.0, 0.7, "held", tier="COOLDOWN", anti_windup_active=True
    ),
}


@pytest.mark.parametrize("why", ["weather prediction off", *LADDER])
def test_the_learned_layer_is_not_asked(freezer, monkeypatch, why):
    freezer.move_to(NOW)
    engine = _engine()
    if why == "weather prediction off":
        engine.config["enable_weather_prediction"] = False
    else:
        monkeypatch.setattr(engine.emergency_layer, "evaluate_layer", lambda **_: LADDER[why])

    asked, _ = _decide(_engine(), ABOVE_THE_REST, TARGET)
    assert "Learned Pre-heat" in asked.reasoning, "asked, a raise this high joins the vote"

    decision, _ = _decide(engine, ABOVE_THE_REST, TARGET)

    assert "Learned Pre-heat" not in decision.reasoning


@pytest.mark.parametrize(("hz", "full_speed"), [(91, True), (58, False)])
def test_a_pump_at_the_maximum_it_publishes_is_at_full_speed(freezer, hz, full_speed):
    freezer.move_to(NOW)
    engine = _engine()

    _decide(engine, None, TARGET, replace(_state(TARGET, hz=hz), compressor_hz_max=91))

    assert engine.predictor.told["compressor_saturated"] is full_speed
