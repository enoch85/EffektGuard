"""The monthly price-timing comparison survives a restart.

Its completed days and the day in progress were kept in memory only. Every restart of Home
Assistant and every reload of the integration began again at zero, and the projection had no day to
use until one had ended in the new run (a forum user's question, 2026-12-06).
"""

from __future__ import annotations

import asyncio
import sys
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from itertools import product
from unittest.mock import patch

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.storage import Store
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.const import DOMAIN, STORAGE_KEY_LEARNING

COMPLETED_DAYS = (12.0, -8.0)  # SEK - a day bought under its average price, and one over it
TODAY_SO_FAR = 3.0  # SEK
OFFSET_ON_THE_PUMP = 2.0  # stored beside the comparison, and restored whatever becomes of it
SAVED_AT = datetime(2026, 1, 15, 10, 0, 10, tzinfo=timezone.utc)
A_DAY = timedelta(days=1)
STILL_TODAY = (sum(COMPLETED_DAYS), len(COMPLETED_DAYS), TODAY_SO_FAR, True)
# The day that was in progress has ended, and counts as it stood
ENDED = (sum(COMPLETED_DAYS) + TODAY_SO_FAR, len(COMPLETED_DAYS) + 1, 0.0, False)


def _books(coordinator) -> tuple[float, int, float, bool]:
    """SEK of the completed days and how many, SEK today so far and whether today was observed."""
    calculator = coordinator.savings_calculator
    return (
        calculator._total_spot_savings,
        calculator._optimization_days,
        coordinator._daily_spot_savings,
        coordinator._daily_spot_comparison_observed,
    )


async def _a_run_with_books(hass, today: float = TODAY_SO_FAR, observed: bool = True):
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={})
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    for day in COMPLETED_DAYS:
        coordinator.savings_calculator.record_spot_savings(day)
    coordinator._daily_spot_savings = today
    coordinator._daily_spot_comparison_observed = observed
    return entry, coordinator


@pytest.mark.parametrize(
    ("today", "observed", "saved_by", "stopped_after", "started_after", "books"),
    [
        (TODAY_SO_FAR, True, "async_shutdown", timedelta(0), timedelta(0), STILL_TODAY),
        (
            TODAY_SO_FAR,
            True,
            "_save_thermal_predictor_immediate",
            timedelta(0),
            timedelta(0),
            STILL_TODAY,
        ),
        (TODAY_SO_FAR, True, "async_shutdown", timedelta(0), A_DAY, ENDED),
        (TODAY_SO_FAR, True, "async_shutdown", timedelta(0), 7 * A_DAY, ENDED),
        (TODAY_SO_FAR, True, "async_shutdown", A_DAY, timedelta(0), ENDED),
        (0.0, True, "async_shutdown", timedelta(0), A_DAY, (4.0, 3, 0.0, False)),
        (0.0, False, "async_shutdown", timedelta(0), A_DAY, (4.0, 2, 0.0, False)),
        (0.0, False, "async_shutdown", timedelta(0), timedelta(0), (4.0, 2, 0.0, False)),
    ],
    ids=[
        "Home Assistant stopped",
        "only a cycle's own save was made",
        "started the day after",
        "started a week later",
        "stopped after midnight, before a cycle of the new day",
        "a day at exactly zero",
        "a day without a reading",
        "a day without a reading yet",
    ],
)
async def test_the_comparison_is_there_after_a_restart(
    hass, hass_storage, freezer, today, observed, saved_by, stopped_after, started_after, books
):
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass, today, observed)
    freezer.move_to(SAVED_AT + stopped_after)
    await getattr(before, saved_by)()

    freezer.move_to(SAVED_AT + stopped_after + started_after)
    after = await _create_coordinator(hass, entry)  # restart

    assert _books(after) == pytest.approx(
        books
    ), f"(SEK completed, days, SEK today, today observed) after the restart: {_books(after)}"


async def test_a_day_that_ended_is_counted_once_however_often_home_assistant_restarts(
    hass, hass_storage, freezer
):
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    await before.async_shutdown()

    freezer.move_to(SAVED_AT + A_DAY)
    restarts = [await _create_coordinator(hass, entry) for _ in range(2)]  # nothing saved between
    await restarts[-1]._save_thermal_predictor_immediate()  # a cycle's own save
    restarts.append(await _create_coordinator(hass, entry))

    assert [_books(run) for run in restarts] == [pytest.approx(ENDED)] * len(restarts)


@pytest.mark.parametrize(
    "unreadable",
    [
        {"price_comparison": None},
        {"days": -2},
        {"days": 2.5},
        {"days": 0},
        {"days": timedelta.max.days + 1},
        {"total_sek": float("nan")},
        {"total_sek": 10**400},
        {"total_sek": sys.float_info.max},
        {"day_sek": float("inf")},
        {"day_sek": 10**400},
        {"day_sek": sys.float_info.max},
        {"total_sek": sys.float_info.max, "days": 60, "day_sek": sys.float_info.max / 32},
        {"day": (SAVED_AT + 2 * A_DAY).date().isoformat()},
        {"day_observed": "yes"},
    ],
    ids=[
        "not a block",
        "fewer than no days",
        "half a day",
        "an amount and no days",
        "more days than a timedelta holds",
        "not an amount",
        "an amount no float holds",
        "an amount whose month no float holds",
        "no end to today's",
        "today's no float holds",
        "today's month no float holds",
        "a total no float holds once today is counted",
        "a day to come",
        "not yes or no",
    ],
)
async def test_a_stored_comparison_that_cannot_be_read_is_left_out_alone(
    hass, hass_storage, freezer, unreadable
):
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    before.last_applied_offset = OFFSET_ON_THE_PUMP
    await before.async_shutdown()
    stored = hass_storage[STORAGE_KEY_LEARNING]["data"]
    stored["price_comparison"] = unreadable.get(
        "price_comparison", {**stored["price_comparison"], **unreadable}
    )

    after = await _create_coordinator(hass, entry)  # restart

    started_again = (*_books(after), after.savings_calculator.average_daily_spot_savings)
    assert (started_again, after.last_applied_offset) == (
        (0.0, 0, 0.0, False, 0.0),
        OFFSET_ON_THE_PUMP,
    )


UNREADABLE = {
    "a string": "not what was stored",
    "a number for its list": {"observations": 5, "state_history": 5, "patterns": 5, "starts": 5},
    "a number": 5,
    "a word for its number": {"value": "not a number"},
    "too large a number": {"lookback_hours": sys.maxsize},
    "an empty reading": {"state_history": [{}]},
}


@pytest.mark.parametrize(
    ("section", "stored_as"),
    [
        (None, None),
        *product(
            ("thermal_model", "thermal_predictor", "weather_patterns"),
            ("a string", "a number for its list"),
        ),
        ("thermal_predictor", "too large a number"),
        ("thermal_predictor", "an empty reading"),
        ("last_offset", "a string"),
        ("last_offset", "a word for its number"),
        ("dhw_state", "a number"),
        ("immersion_start", "a number for its list"),
    ],
)
async def test_a_stored_section_that_cannot_be_read_does_not_take_the_others_with_it(
    hass, hass_storage, freezer, section, stored_as
):
    """The start restored one section after another and stopped at the first it could not read:
    the room history after it, hot water's record, the immersion start and the comparison were lost.
    A number where the section's list was raised out of the start, and EffektGuard did not set up.
    """
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    hot_water = before.dhw_optimizer
    hot_water.learned_heating_rate, hot_water.last_legionella_boost = 9.5, SAVED_AT  # °C/h
    before.engine.immersion_start.restore({"starts": [[SAVED_AT.isoformat(), -820.0]]})
    before.savings_calculator.update_baseline_peak(6.0)  # kW
    before.thermal_predictor.record_state(SAVED_AT, 21.0, -5.0, 0.0, 35.0, -150.0)
    before.last_applied_offset = OFFSET_ON_THE_PUMP
    await before.async_shutdown()
    stored = hass_storage[STORAGE_KEY_LEARNING]["data"]
    if section:
        assert section in stored  # anchor
        stored[section] = UNREADABLE[stored_as]

    after = await _create_coordinator(hass, entry)  # restart

    kept = (
        after.dhw_optimizer.learned_heating_rate,
        after.dhw_optimizer.last_legionella_boost,
        after.engine.immersion_start.started,
        after.savings_calculator.baseline_monthly_peak,
        len(after.thermal_predictor.state_history),
    )
    expected = (
        *((None, None) if section == "dhw_state" else (9.5, SAVED_AT)),
        None if section == "immersion_start" else -820.0,
        6.0,
        0 if section == "thermal_predictor" else 1,
    )
    assert (kept, _books(after)) == (expected, pytest.approx(STILL_TODAY))


@pytest.mark.parametrize(
    "failure", [HomeAssistantError("Input/output error"), asyncio.CancelledError()], ids=repr
)
async def test_a_start_that_ends_before_it_has_read_the_store_leaves_it_alone(
    hass, hass_storage, freezer, failure
):
    """Home Assistant shuts down what a failed start had set up. That saved learning which had not
    been read, so nothing at all, over all that was stored.
    """
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    await before.async_shutdown()
    stored = deepcopy(hass_storage[STORAGE_KEY_LEARNING])
    load = Store.async_load

    async def fail(store):
        if store.key == STORAGE_KEY_LEARNING:
            raise failure
        return await load(store)

    with patch.object(Store, "async_load", fail):
        assert not await hass.config_entries.async_setup(entry.entry_id)

    assert hass_storage[STORAGE_KEY_LEARNING] == stored
