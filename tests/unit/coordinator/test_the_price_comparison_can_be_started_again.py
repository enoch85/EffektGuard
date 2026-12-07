"""The monthly price-timing comparison can be started again.

It is kept across restarts, so a day with a wrong price or power reading stayed in its average for
good. There was no action to start it again.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

from custom_components.effektguard import (
    _async_register_services,
    _async_unregister_services,
    _create_coordinator,
)
from custom_components.effektguard.const import DAYS_PER_MONTH, DOMAIN
from custom_components.effektguard.sensor import SENSORS, EffektGuardSensor

from tests.unit.coordinator.test_the_price_comparison_survives_a_restart import (
    COMPLETED_DAYS,
    SAVED_AT,
    _a_run_with_books,
    _books,
)

ACTION = "reset_price_comparison"
STARTED_AGAIN = (0.0, 0, 0.0, False)  # no completed days, and nothing of today
SHOWN_BEFORE = sum(COMPLETED_DAYS) / len(COMPLETED_DAYS) * DAYS_PER_MONTH  # SEK
OFF_PERIOD_PEAK_KW = 6.0
HEATING_RATE = 9.5  # °C/h - hot water's learned rate, stored beside the comparison
HEATING_RATE_LEARNED_SINCE = 12.0


async def _a_run_that_takes_the_action(hass):
    entry, coordinator = await _a_run_with_books(hass)
    coordinator.dhw_optimizer.learned_heating_rate = HEATING_RATE
    await coordinator._save_learned_data(
        coordinator.adaptive_learning, coordinator.thermal_predictor, coordinator.weather_learner
    )  # the hourly save: the comparison is stored
    hass.data[DOMAIN] = {entry.entry_id: coordinator}
    await _async_register_services(hass)
    return entry, coordinator


async def test_the_action_starts_the_comparison_again_and_a_restart_keeps_it_so(
    hass, hass_storage, freezer
):
    freezer.move_to(SAVED_AT)
    entry, coordinator = await _a_run_that_takes_the_action(hass)
    hass.config_entries.async_update_entry(entry, data={"enable_optimization": False})  # also off
    calculator = coordinator.savings_calculator
    calculator.update_baseline_peak(OFF_PERIOD_PEAK_KW)
    coordinator.data = {  # as a cycle publishes it
        "savings": calculator.estimate_monthly_savings(
            coordinator.peak_this_month,
            calculator.baseline_monthly_peak,
            calculator.average_daily_spot_savings,
        )
    }
    sensor = EffektGuardSensor(
        coordinator, entry, next(d for d in SENSORS if d.key == "savings_estimate")
    )
    assert sensor.native_value == SHOWN_BEFORE  # anchor: a comparison is shown
    shown = []  # what the sensor reads each time the entities are told to update
    coordinator.async_add_listener(lambda: shown.append(sensor.native_value))
    coordinator.nibe.set_curve_offset = AsyncMock()

    await hass.services.async_call(DOMAIN, ACTION, {}, blocking=True)

    after = await _create_coordinator(hass, entry)  # restarted with nothing else saved
    assert (_books(coordinator), _books(after)) == (STARTED_AGAIN, STARTED_AGAIN)
    # Shown at once, with no pump to read: a refresh would have failed and taken the entities away
    assert (shown, coordinator.last_update_success) == ([0.0], True)
    # Only the comparison: not the OFF-period peak, not what is learned, not the pump
    assert calculator.baseline_monthly_peak == OFF_PERIOD_PEAK_KW
    assert after.dhw_optimizer.learned_heating_rate == HEATING_RATE
    coordinator.nibe.set_curve_offset.assert_not_awaited()


async def test_the_action_waits_for_a_cycle_that_is_saving(hass, hass_storage, freezer):
    """A cycle holds the control lock while it saves. A save the action made in the middle of it
    was overwritten with what the cycle had read, and what was learned since went back."""
    freezer.move_to(SAVED_AT)
    entry, coordinator = await _a_run_that_takes_the_action(hass)
    coordinator.dhw_optimizer.learned_heating_rate = HEATING_RATE_LEARNED_SINCE
    storage = coordinator.learning_store._io
    read = storage.async_load
    has_read, let_go = asyncio.Event(), asyncio.Event()

    async def a_slow_read():
        contents = await read()
        has_read.set()
        await let_go.wait()
        return contents

    async def a_cycle_that_saves():
        async with coordinator._control_lock:
            await coordinator._save_thermal_predictor_immediate()

    storage.async_load = a_slow_read
    cycle = hass.async_create_task(a_cycle_that_saves())
    reading = asyncio.ensure_future(has_read.wait())
    # Until the cycle's save has read the stored data - or is done, if it reads none
    await asyncio.wait({cycle, reading}, return_when=asyncio.FIRST_COMPLETED)
    reading.cancel()
    storage.async_load = read
    take_the_lock = coordinator._control_lock.acquire
    at_the_lock = asyncio.Event()

    async def a_seen_wait_for_the_lock():
        at_the_lock.set()
        return await take_the_lock()

    coordinator._control_lock.acquire = a_seen_wait_for_the_lock
    action = hass.async_create_task(hass.services.async_call(DOMAIN, ACTION, {}, blocking=True))
    waiting = asyncio.ensure_future(at_the_lock.wait())
    # Until the action waits for the cycle - or is done, if it waits for none
    await asyncio.wait({action, waiting}, return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()
    let_go.set()
    await asyncio.gather(cycle, action)

    after = await _create_coordinator(hass, entry)  # restart

    assert (_books(after), after.dhw_optimizer.learned_heating_rate) == (
        STARTED_AGAIN,
        HEATING_RATE_LEARNED_SINCE,
    )


async def test_the_action_goes_when_the_integration_is_removed(hass):
    await _async_register_services(hass)
    assert hass.services.has_service(DOMAIN, ACTION)  # anchor: it was there

    _async_unregister_services(hass)

    assert not hass.services.async_services().get(DOMAIN)
