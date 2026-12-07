"""The trends read only a fresh, continuous run of measurements, counted in control cycles."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from custom_components.effektguard.const import (
    SAMPLES_PER_HOUR,
    UPDATE_INTERVAL_MINUTES,
    WEATHER_DAILY_MEAN_HOURS,
)
from custom_components.effektguard.optimization.prediction_layer import ThermalStatePredictor

# A control cycle's start: the coordinator runs at :00:10, :05:10, ...
NOW = datetime(2026, 1, 15, 0, 0, 10, tzinfo=timezone.utc)
SAMPLES = WEATHER_DAILY_MEAN_HOURS * SAMPLES_PER_HOUR + 1  # a day of cycles, both ends
CADENCE = timedelta(minutes=UPDATE_INTERVAL_MINUTES)


def _record(predictor, timestamp, indoor=21.0):
    predictor.record_state(timestamp, indoor, 0.0, 0.0, 35.0, -100.0)


def _used(predictor) -> int:
    """How many readings the trends read: the continuous run that ends at a recent one."""
    return predictor.get_outdoor_trend()["samples"]


def test_repeated_and_out_of_order_reads_do_not_invent_time(freezer):
    freezer.move_to(NOW)
    predictor = ThermalStatePredictor()
    _record(predictor, NOW)
    _record(predictor, NOW, 22.0)
    _record(predictor, NOW - CADENCE, 19.0)
    assert len(predictor.state_history) == 1
    assert predictor.state_history[-1].indoor_temp == 22.0
    assert predictor._calculate_prediction_confidence() == 0.0


def test_room_trend_uses_real_elapsed_time_across_the_repeated_hour(freezer):
    end = datetime(2026, 10, 25, 3, 30, tzinfo=ZoneInfo("Europe/Stockholm"))
    freezer.move_to(end)
    predictor = ThermalStatePredictor()
    for i in range(SAMPLES):
        t = (end.astimezone(timezone.utc) - (SAMPLES - i - 1) * CADENCE).astimezone(end.tzinfo)
        _record(predictor, t, 21.0 + i * 0.01)
    assert predictor.get_current_trend()["rate_per_hour"] == pytest.approx(0.01 * SAMPLES_PER_HOUR)


def test_outdoor_trend_uses_real_elapsed_time_across_the_repeated_hour(freezer):
    end = datetime(2026, 10, 25, 3, 30, tzinfo=ZoneInfo("Europe/Stockholm"))
    freezer.move_to(end)
    predictor = ThermalStatePredictor()
    for i in range(SAMPLES):
        t = (end.astimezone(timezone.utc) - (SAMPLES - i - 1) * CADENCE).astimezone(end.tzinfo)
        predictor.record_state(t, 21.0, i * 0.02, 0.0, 35.0, -100.0)
    assert predictor.get_outdoor_trend()["rate_per_hour"] == pytest.approx(0.02 * SAMPLES_PER_HOUR)


def test_a_day_whose_newest_reading_is_dated_after_now_is_not_used(freezer):
    ahead = NOW + CADENCE
    freezer.move_to(ahead)
    predictor = ThermalStatePredictor()
    for i in range(SAMPLES):
        _record(predictor, ahead - (SAMPLES - i - 1) * CADENCE)
    assert _used(predictor) == SAMPLES, "the same day, read when it was measured"

    freezer.move_to(NOW)
    assert _used(predictor) == 0


def test_a_restored_snapshot_dated_in_the_future_does_not_keep_the_present_out(freezer):
    freezer.move_to(NOW)
    predictor = ThermalStatePredictor()
    for i in range(SAMPLES):
        _record(predictor, NOW - (SAMPLES - i - 1) * CADENCE)
    stored = predictor.to_dict()
    ahead = dict(stored["state_history"][-1], timestamp=(NOW + timedelta(days=2)).isoformat())
    stored["state_history"].append(ahead)

    predictor = ThermalStatePredictor.from_dict(stored)
    assert _used(predictor) == SAMPLES, "the real day behind the future snapshot is kept"

    later = NOW + CADENCE
    freezer.move_to(later)
    _record(predictor, later)
    assert predictor.state_history[-1].timestamp == later


def test_a_clock_that_ran_ahead_does_not_keep_the_present_out(freezer):
    freezer.move_to(NOW)
    predictor = ThermalStatePredictor()
    _record(predictor, NOW + timedelta(days=2))
    _record(predictor, NOW)
    assert [snapshot.timestamp for snapshot in predictor.state_history] == [NOW]


# A reading dated late in its cycle, up to the start of the next one, still belongs to it.
LATE = [timedelta(0), timedelta(seconds=1), CADENCE - timedelta(seconds=1)]


def test_a_reading_belongs_to_the_cycle_it_is_dated_in(freezer):
    freezer.move_to(NOW + 2 * CADENCE)
    predictor = ThermalStatePredictor()
    _record(predictor, NOW, 21.0)
    _record(predictor, NOW + CADENCE - timedelta(seconds=1), 21.5)
    assert [s.indoor_temp for s in predictor.state_history] == [21.5], "one reading per cycle"
    _record(predictor, NOW + CADENCE, 22.0)
    assert [s.indoor_temp for s in predictor.state_history] == [21.5, 22.0]


def _day_with_missed_cycles(missed, late=timedelta(0), which="after"):
    """A day of readings ending now, `missed` consecutive cycles left out halfway. The reading just
    "before" the gap, just "after" it, or the "last" one lands `late` after its cycle."""
    predictor = ThermalStatePredictor()
    gap = range(SAMPLES // 2, SAMPLES // 2 + missed)
    late_at = {"before": gap.start - 1, "after": gap.stop, "last": SAMPLES + missed - 1}[which]
    for i in range(SAMPLES + missed):
        if i in gap:
            continue
        timestamp = NOW - (SAMPLES + missed - i - 1) * CADENCE
        if i == late_at:
            timestamp += late
        _record(predictor, timestamp)
    return predictor


@pytest.mark.parametrize("late", LATE, ids=str)
@pytest.mark.parametrize("which", ["after", "last"])
def test_one_missed_cycle_keeps_the_day_when_a_reading_runs_late(freezer, which, late):
    freezer.move_to(NOW + CADENCE)  # the next cycle decides before it records
    assert _used(_day_with_missed_cycles(1, late, which)) == SAMPLES


@pytest.mark.parametrize("late", LATE, ids=str)
def test_two_missed_cycles_break_the_history_after_a_late_reading(freezer, late):
    freezer.move_to(NOW + CADENCE)
    predictor = _day_with_missed_cycles(2, late, "before")
    assert _used(predictor) == SAMPLES - SAMPLES // 2, "after the gap only"


@pytest.mark.parametrize("late", LATE, ids=str)
@pytest.mark.parametrize(("missed", "used"), [(1, True), (2, False)])
def test_two_missed_cycles_at_the_end_leave_the_day_stale(freezer, missed, used, late):
    freezer.move_to(NOW + late)
    predictor = _day_with_missed_cycles(0, late, "last")
    freezer.move_to(NOW + (missed + 1) * CADENCE)  # the next cycle that runs, before it records
    assert (_used(predictor) > 0) is used
