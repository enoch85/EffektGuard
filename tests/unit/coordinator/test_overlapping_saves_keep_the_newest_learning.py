"""A save that overlaps another does not put older learning back.

The save a scheduled cycle makes, and the one made when a hot-water hygiene cycle is seen, read the
stored learning back, change their own part and write all of it. A save the coordinator made while
they were reading was overwritten with what they had read - and the save at Home Assistant's stop
waits for no cycle. The other stored sections were then stored as they stood at the save before, and
a restart restored that.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from custom_components.effektguard import _create_coordinator

from tests.unit.coordinator.test_the_price_comparison_survives_a_restart import (
    SAVED_AT,
    TODAY_SO_FAR,
    _a_run_with_books,
    _books,
)

# Hot water's learned heating rate (°C/h) and its observations; the degree minutes of the
# shallowest immersion start seen; the last hygiene cycle; the room snapshots; today's SEK so far
STORED_FIRST = (9.5, 4, -900.0, SAVED_AT - timedelta(days=7), 0, TODAY_SO_FAR)
LEARNED_SINCE = (12.0, 5, -820.0, SAVED_AT, 1, 2 * TODAY_SO_FAR)


def _learn(coordinator, learned) -> None:
    rate, observations, immersion_start, hygiene_cycle, snapshots, today = learned
    hot_water = coordinator.dhw_optimizer
    hot_water.learned_heating_rate, hot_water.heating_rate_observations = rate, observations
    hot_water.last_legionella_boost = hygiene_cycle
    coordinator.engine.immersion_start.restore(
        {"starts": [[hygiene_cycle.isoformat(), immersion_start]]}
    )
    for _ in range(snapshots):
        coordinator.thermal_predictor.record_state(SAVED_AT, 21.0, -5.0, 0.0, 35.0, -150.0)
    coordinator._daily_spot_savings = today


def _learned(coordinator) -> tuple:
    hot_water = coordinator.dhw_optimizer
    return (
        hot_water.learned_heating_rate,
        hot_water.heating_rate_observations,
        coordinator.engine.immersion_start.started,
        hot_water.last_legionella_boost,
        len(coordinator.thermal_predictor.state_history),
        _books(coordinator)[2],
    )


async def _until(waited_for: asyncio.Event, task: asyncio.Task) -> None:
    """Until the event is set - or the task is done, if it never comes to setting it."""
    waiting = asyncio.ensure_future(waited_for.wait())
    await asyncio.wait({task, waiting}, return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()


@pytest.mark.parametrize("save", ["_save_thermal_predictor_immediate", "_save_dhw_state_immediate"])
async def test_a_stop_while_a_save_is_under_way_keeps_what_was_learned(
    hass, hass_storage, freezer, save
):
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    _learn(before, STORED_FIRST)
    await before._save_learned_data(
        before.adaptive_learning, before.thermal_predictor, before.weather_learner
    )  # the hourly save
    _learn(before, LEARNED_SINCE)
    storage = before.learning_store._io
    read = storage.async_load
    has_read, let_go = asyncio.Event(), asyncio.Event()

    async def a_slow_read():
        contents = await read()
        has_read.set()
        await let_go.wait()
        return contents

    storage.async_load = a_slow_read
    under_way = hass.async_create_task(getattr(before, save)())
    await _until(has_read, under_way)
    storage.async_load = read
    its_turn = getattr(before, "_learning_store_lock", None)  # none where saves take no turns
    waits_its_turn = asyncio.Event()
    if its_turn is not None:
        take_a_turn = its_turn.acquire

        async def a_seen_wait_for_a_turn():
            waits_its_turn.set()
            return await take_a_turn()

        its_turn.acquire = a_seen_wait_for_a_turn
    stop = hass.async_create_task(before.async_shutdown())  # Home Assistant stops
    await _until(waits_its_turn, stop)  # the stop has saved, or waits for the save under way
    let_go.set()
    await asyncio.gather(under_way, stop)

    after = await _create_coordinator(hass, entry)  # restart

    assert _learned(after) == LEARNED_SINCE, (
        f"A restart restored {_learned(after)} (hot water's heating rate and observations, the "
        f"immersion start, the hygiene cycle, room snapshots, SEK today): {save} wrote the stored "
        f"data it had read over the save made at the stop."
    )
