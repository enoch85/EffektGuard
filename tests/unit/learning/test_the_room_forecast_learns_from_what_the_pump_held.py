"""The room forecast is fitted on the offset the pump held through each hour, not on a reading.

A pump's offset moves inside the hour: on a real F750 it did in 74 of 266 hours (25 November to 6
December 2026, five-minute readings). One reading an hour then says little about the heat the house
got, and a forecast fitted on readings mis-states what a held offset does.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from random import Random
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.nibe_adapter import NibeState
from custom_components.effektguard.const import (
    DOMAIN,
    LEARNING_CONFIDENCE_THRESHOLD,
    UPDATE_INTERVAL_MINUTES,
)
from custom_components.effektguard.optimization.adaptive_learning import AdaptiveThermalModel
from custom_components.effektguard.optimization.decision_engine import OptimizationDecision
from custom_components.effektguard.optimization.learning_types import AdaptiveThermalObservation
from custom_components.effektguard.optimization.thermal_forecast import fit_forecast
from custom_components.effektguard.utils.volatile_helpers import OffsetVolatilityTracker

NOW = datetime(2026, 1, 15, 0, 0, 10, tzinfo=timezone.utc)  # a control cycle's start
HOURS = 6
WATCHED_HOURS = 720  # the house below
THE_LAST_HOUR = NOW + timedelta(hours=WATCHED_HOURS - 1)
CYCLES_PER_HOUR = 60 // UPDATE_INTERVAL_MINUTES
# The house below settles a twelfth of the way each hour towards 0.8 C per degree of held offset.
SETTLING, GAIN = 1 / 12, 0.8
RISE_PER_HELD_DEGREE = GAIN * (1 - (1 - SETTLING) ** HOURS)  # after HOURS hours


def observe_an_hour(model, start, room, outdoor, register, held_before=None):
    """An observation at `start`, as the coordinator makes it, then one read per control cycle.

    `register[c]` is what the pump holds from cycle c on, cycle 0 being the observation's own;
    each read confirms what the cycle before left, and the first one `held_before`.
    """
    for cycle, held in enumerate(register):
        read_at = start + timedelta(minutes=UPDATE_INTERVAL_MINUTES * cycle)
        before = register[cycle - 1] if cycle else (held if held_before is None else held_before)
        model.track_applied_offset(read_at, before, held)
        if cycle == 0:
            model.record_observation(read_at, room, outdoor, held)


def a_house_with_varied_heating(quarters_raised: int = 4, gain=GAIN) -> AdaptiveThermalModel:
    """A first-order house watched for 30 days, its offset moving between -2, 0 and +2.

    The pump holds each hour's offset for `quarters_raised` quarters of the hour and 0 for the
    rest, and the room answers to what it held.
    """
    rng = Random(47)
    model = AdaptiveThermalModel()
    room, last = 21.0, 0.0
    for hour in range(WATCHED_HOURS):
        outdoor = rng.uniform(-12.0, 2.0)
        offset = rng.choice([-2.0, 0.0, 2.0])
        raised = 3 * quarters_raised
        register = [offset] * raised + [0.0] * (CYCLES_PER_HOUR - raised)
        observe_an_hour(model, NOW + timedelta(hours=hour), round(room, 1), outdoor, register, last)
        last = register[-1]
        held = offset * quarters_raised / 4
        room += (21.0 + 0.6 * (outdoor + 5.0) + gain * held - room) * SETTLING
    return model


def test_an_observation_carries_the_offset_the_pump_held_over_its_hour():
    model = AdaptiveThermalModel()
    # +2 for the first quarter of the hour, then the curve: the reading at each hour says +2.
    quarter_raised = [2.0] * 3 + [0.0] * 9
    observe_an_hour(model, NOW, 21.0, -5.0, quarter_raised)
    observe_an_hour(model, NOW + timedelta(hours=1), 21.0, -5.0, quarter_raised, held_before=0.0)

    first, second = model.observations
    assert first.applied_offset_mean is None, "nothing was followed before the first observation"
    assert second.heating_offset == 2.0
    assert second.applied_offset_mean == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("break_", "followed"),
    [
        ("moved_by_something_else", [None, None, 1.0]),
        ("not_a_number", [None, None, 1.0]),
        ("two_cycles_unread", [None, None, 1.0]),
        # One missed cycle is allowed, however late in its own cycle the next read comes.
        ("one_cycle_unread_and_the_next_late", [None, 1.0, 1.0]),
        # The hour's last read is where the next hour starts: neither was followed end to end.
        ("its_last_read_missing", [None, None, None]),
    ],
)
def test_an_hour_that_was_not_followed_has_no_held_offset(break_, followed):
    model = AdaptiveThermalModel()
    for cycle in range(2 * CYCLES_PER_HOUR + 1):
        read_at = NOW + timedelta(minutes=UPDATE_INTERVAL_MINUTES * cycle)
        read = 1.0
        if cycle == 6 and break_ == "moved_by_something_else":
            read = 2.0  # the pump reports a value EffektGuard never left there; it is put back
        if cycle == 6 and break_ == "not_a_number":
            read = float("nan")
        if cycle in (6, 7) and break_ == "two_cycles_unread":
            continue
        if cycle == 6 and break_ == "one_cycle_unread_and_the_next_late":
            continue
        if cycle == 7 and break_ == "one_cycle_unread_and_the_next_late":
            read_at += timedelta(seconds=2)
        if not (cycle == CYCLES_PER_HOUR and break_ == "its_last_read_missing"):
            model.track_applied_offset(read_at, read, 1.0)
        if cycle % CYCLES_PER_HOUR == 0:
            model.record_observation(read_at, 21.0, -5.0, 1.0)

    assert [o.applied_offset_mean for o in model.observations] == followed


async def test_the_coordinator_follows_the_register_every_cycle(hass, freezer):
    """The control loop's own cycles, with the write landing inside the hour."""
    freezer.move_to(NOW)
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={})
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    pump = {"offset": 0, "read_at": NOW}

    async def read():
        return NibeState(
            outdoor_temp=-5.0,
            indoor_temp=21.0,
            supply_temp=35.0,
            return_temp=30.0,
            degree_minutes=-100.0,
            current_offset=float(pump["offset"]),
            is_heating=True,
            is_hot_water=False,
            timestamp=pump["read_at"],
        )

    async def write(offset, **_):
        pump["offset"] = int(offset)
        return pump["offset"]

    coordinator.nibe = MagicMock(
        get_current_state=AsyncMock(side_effect=read),
        is_enhanced_ventilation_active=AsyncMock(return_value=False),
        set_curve_offset=AsyncMock(side_effect=write),
    )
    # +2 for the first three cycles of the hour, then the curve.
    proposals = [2.0] * 3 + [0.0] * 10
    coordinator.engine = MagicMock(
        calculate_decision=MagicMock(
            side_effect=lambda *a, **k: OptimizationDecision(
                offset=proposals.pop(0), reasoning="proposed"
            )
        )
    )
    coordinator._startup_grace_timeout = NOW - timedelta(seconds=5)
    coordinator._startup_update_count = coordinator._startup_grace_updates
    coordinator._offset_volatility_tracker = OffsetVolatilityTracker(
        time_source=lambda: pump["read_at"].timestamp()
    )
    coordinator._update_peak_tracking = AsyncMock()
    coordinator._save_thermal_predictor_immediate = AsyncMock()
    coordinator._save_learned_data = AsyncMock()
    coordinator._schedule_aligned_refresh = MagicMock()
    held = []
    for cycle in range(CYCLES_PER_HOUR + 1):
        pump["read_at"] = NOW + timedelta(minutes=UPDATE_INTERVAL_MINUTES * cycle)
        # Each cycle reads the pump on time; its decision and write end a moment later.
        freezer.move_to(pump["read_at"] + timedelta(milliseconds=300))
        await coordinator._drive_the_pump(scheduled=True)
        held.append(pump["offset"])

    assert held[0] == 2 and held[-2] == 0, f"the register moved inside the hour: {held}"
    first, second = coordinator.adaptive_learning.observations
    assert (first.timestamp, second.timestamp) == (NOW, NOW + timedelta(hours=1))
    assert first.applied_offset_mean is None
    assert second.applied_offset_mean == pytest.approx(sum(held[:-1]) / CYCLES_PER_HOUR)


@pytest.mark.parametrize("quarters_raised", [4, 1], ids=["held all hour", "held a quarter"])
def test_the_forecast_learns_what_a_held_degree_does(freezer, quarters_raised):
    """Held for a quarter of each hour, the readings still say 2 where the pump held 0.5."""
    freezer.move_to(THE_LAST_HOUR)
    model = a_house_with_varied_heating(quarters_raised)
    forecast = model.forecast(HOURS)

    assert forecast is not None and forecast.skill >= LEARNING_CONFIDENCE_THRESHOLD
    assert max(o.heating_offset for o in model.observations) == 2.0
    assert forecast.coefficients[3] == pytest.approx(RISE_PER_HELD_DEGREE, rel=0.1)
    # It speaks only for offsets it saw held: no six hours averaged more than this.
    assert forecast.offset_range[1] <= 2.0 * quarters_raised / 4
    room, outdoor = sum(forecast.room_range) / 2, sum(forecast.outdoor_range) / 2
    assert forecast.room_after(room, outdoor, 0.0) is not None
    assert forecast.room_after(room, outdoor, 2.5) is None


def test_a_longer_hour_weighs_more_in_what_the_pump_held():
    """A read lands anywhere in its control cycle: here the hours are 55 and 65 minutes long."""
    rng = Random(47)
    rise = 0.5  # C per degree held over the two hours ahead
    history, at = [], NOW
    for i in range(400):
        minutes = 65 if i % 2 else 55
        at += timedelta(minutes=minutes)
        history.append(
            AdaptiveThermalObservation(
                at, 21.0, rng.uniform(-12.0, 2.0), 0.0, minutes / 60, rng.choice([-2.0, 0.0, 2.0])
            )
        )
    rooms = [21.0, 21.0]
    for first, second in zip(history[1:], history[2:]):
        outdoor = (first.outdoor_temp + second.outdoor_temp) / 2
        held = (
            first.applied_offset_mean * first.time_delta_hours
            + second.applied_offset_mean * second.time_delta_hours
        ) / 2
        rooms.append(rooms[-2] + 0.2 * (21.0 - rooms[-2]) + 0.05 * outdoor + rise * held)
    history = [replace(o, indoor_temp=room) for o, room in zip(history, rooms)]

    forecast = fit_forecast(history, 2)

    assert forecast.coefficients[3] == pytest.approx(rise)
    assert forecast.max_error < 1e-6


def test_a_house_that_cools_under_more_offset_gets_no_forecast(freezer):
    """Whatever made that so, a raise sized from it would be a cut."""
    freezer.move_to(THE_LAST_HOUR)
    assert a_house_with_varied_heating().forecast(HOURS) is not None

    assert a_house_with_varied_heating(gain=-GAIN).forecast(HOURS) is None


@pytest.mark.parametrize(
    "clock", [timedelta(days=7), -timedelta(days=2)], ids=["after an outage", "put back"]
)
def test_a_history_that_does_not_end_now_gives_no_forecast(freezer, clock):
    """The first decision after an outage, or after a clock that ran ahead, sees the old history."""
    model = a_house_with_varied_heating()
    freezer.move_to(THE_LAST_HOUR + timedelta(minutes=65))  # the next observation a cycle late
    assert model.forecast(HOURS) is not None

    freezer.move_to(THE_LAST_HOUR + clock)

    assert model.forecast(HOURS) is None


def test_readings_alone_do_not_make_a_forecast(freezer):
    """A store written before the held offset existed has one reading an hour: kept, not trusted."""
    freezer.move_to(THE_LAST_HOUR)
    stored = a_house_with_varied_heating().to_dict()
    for observation in stored["observations"]:
        del observation["applied_offset_mean"]

    restored = AdaptiveThermalModel.from_dict(stored)

    assert len(restored.observations) == len(stored["observations"])
    assert restored.forecast(HOURS) is None


@pytest.mark.parametrize("hour", ["not followed", "followed for its second half only"])
def test_an_origin_with_an_unfollowed_hour_ahead_is_left_out(hour):
    """The coldest rooms of the training half each lose the last hour of their six."""
    history = list(a_house_with_varied_heating().observations)
    training = range(len(history) // 2 - HOURS)
    coldest = min(history[i].indoor_temp for i in training)
    lost = {i + HOURS for i in training if history[i].indoor_temp == coldest}
    broken = []
    for i, observation in enumerate(history):
        if i in lost and hour == "not followed":
            observation = replace(observation, applied_offset_mean=None)
        elif i in lost:
            # An extra observation half an hour in: the mean that follows is measured from there.
            halfway = observation.timestamp - timedelta(minutes=30)
            broken.append(replace(history[i - 1], timestamp=halfway, time_delta_hours=0.5))
            observation = replace(observation, time_delta_hours=0.5)
        broken.append(observation)

    assert fit_forecast(history, HOURS).room_range[0] == coldest
    assert fit_forecast(broken, HOURS).room_range[0] > coldest


def test_a_horizon_is_counted_in_real_hours():
    history = list(a_house_with_varied_heating().observations)
    late = [
        replace(o, timestamp=NOW + timedelta(minutes=65 * i), time_delta_hours=65 / 60)
        for i, o in enumerate(history)
    ]

    assert fit_forecast(history, HOURS) is not None
    # Every "six hours" here is six and a half: no origin reaches its target in six real hours.
    assert fit_forecast(late, HOURS) is None


async def test_learning_resumes_after_a_clock_that_ran_ahead(hass, hass_storage, freezer):
    freezer.move_to(NOW + timedelta(days=2))
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={})
    entry.add_to_hass(hass)
    before = await _create_coordinator(hass, entry)
    before.adaptive_learning.record_observation(NOW - timedelta(hours=1), 21.0, -5.0, 0.0)
    before.adaptive_learning.record_observation(NOW + timedelta(days=2), 21.1, -5.0, 0.0)
    await before._save_learned_data(
        before.adaptive_learning, before.thermal_predictor, before.weather_learner
    )

    freezer.move_to(NOW)  # the clock is put right, and Home Assistant restarts
    again = MockConfigEntry(domain=DOMAIN, data={}, options={})
    again.add_to_hass(hass)
    after = await _create_coordinator(hass, again)
    after._save_thermal_predictor_immediate = AsyncMock()
    nibe = NibeState(
        outdoor_temp=-5.0,
        indoor_temp=21.2,
        supply_temp=35.0,
        return_temp=30.0,
        degree_minutes=-100.0,
        current_offset=0.0,
        is_heating=True,
        is_hot_water=False,
        timestamp=NOW,
    )
    await after._record_learning_observations(nibe, None, 0.0)

    stamps = [o.timestamp for o in after.adaptive_learning.observations]
    assert stamps == [NOW - timedelta(hours=1), NOW]
