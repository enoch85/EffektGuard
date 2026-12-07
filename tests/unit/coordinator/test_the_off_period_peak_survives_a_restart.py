"""The OFF-period peak reference survives a restart.

Peaks recorded while EffektGuard is switched off are the reference two attributes of the monthly
price-timing comparison show a later month's peak against. The reference was kept in memory only: a
week with EffektGuard off built it, and the next restart of Home Assistant forgot it.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.nibe_adapter import NibeState
from custom_components.effektguard.const import (
    DOMAIN,
    STORAGE_KEY_LEARNING,
    SWEDISH_EFFECT_TARIFF_SEK_PER_KW_MONTH,
)
from custom_components.effektguard.sensor import SENSORS, EffektGuardSensor

from tests.unit.coordinator.test_the_price_comparison_survives_a_restart import (
    SAVED_AT,
    STILL_TODAY,
    _a_run_with_books,
    _books,
)

STOCKHOLM = ZoneInfo("Europe/Stockholm")
METER = "sensor.house_power"
A_QUARTER_IN_JANUARY = datetime(2026, 1, 15, 10, tzinfo=STOCKHOLM)
A_QUARTER_IN_FEBRUARY = datetime(2026, 2, 3, 10, tzinfo=STOCKHOLM)
OFF_PERIOD_KW = 6.0
FEBRUARY_KW = 4.0
A_LATER_OFF_PERIOD_KW = 8.0


async def _the_meter_reads(hass, freezer, coordinator, quarter: datetime, kw: float) -> None:
    """`kw` from the cycle before the quarter to the one that closes it: the first period a
    coordinator sees is partial, and never billed."""
    hass.states.async_set(METER, str(kw), {"unit_of_measurement": "kW"})
    for minute in (-5, 0, 5, 10, 15):
        now = quarter + timedelta(minutes=minute, seconds=10)
        freezer.move_to(now)
        await coordinator._update_peak_tracking(
            NibeState(
                outdoor_temp=-5.0,
                indoor_temp=21.0,
                supply_temp=35.0,
                return_temp=30.0,
                degree_minutes=-150.0,
                current_offset=0.0,
                is_heating=True,
                is_hot_water=False,
                timestamp=now,
            )
        )


def _shown(coordinator, entry) -> tuple[bool, float | None]:
    """The two attributes, from the estimate as a cycle computes it."""
    calculator = coordinator.savings_calculator
    coordinator.data = {
        "savings": calculator.estimate_monthly_savings(
            current_peak_kw=coordinator.peak_this_month,
            baseline_peak_kw=calculator.baseline_monthly_peak,
            average_spot_savings_per_day=calculator.average_daily_spot_savings,
        )
    }
    sensor = EffektGuardSensor(
        coordinator, entry, next(d for d in SENSORS if d.key == "savings_estimate")
    )
    attributes = sensor.extra_state_attributes
    return attributes["off_period_peak_observed"], attributes["off_period_peak_cost_difference"]


async def test_the_reference_from_an_off_period_is_there_after_a_restart(
    hass, hass_storage, freezer
):
    await hass.config.async_set_time_zone("Europe/Stockholm")
    freezer.move_to(A_QUARTER_IN_JANUARY - timedelta(minutes=10))
    entry = MockConfigEntry(
        domain=DOMAIN, data={"enable_optimization": False, "power_sensor_entity": METER}, options={}
    )
    entry.add_to_hass(hass)
    before = await _create_coordinator(hass, entry)
    await _the_meter_reads(hass, freezer, before, A_QUARTER_IN_JANUARY, OFF_PERIOD_KW)
    hass.config_entries.async_update_entry(entry, data={**entry.data, "enable_optimization": True})
    freezer.move_to(A_QUARTER_IN_FEBRUARY - timedelta(minutes=10))
    before.effect.prune_peaks_for_current_month()  # the first cycle of a new month does
    await _the_meter_reads(hass, freezer, before, A_QUARTER_IN_FEBRUARY, FEBRUARY_KW)
    difference = round((OFF_PERIOD_KW - FEBRUARY_KW) * SWEDISH_EFFECT_TARIFF_SEK_PER_KW_MONTH, 0)
    assert _shown(before, entry) == (True, difference)  # anchor: it is shown before the restart

    await before.async_shutdown()
    after = await _create_coordinator(hass, entry)  # restart

    assert _shown(after, entry) == (True, difference)
    # A later OFF period moves it as it would have without the restart
    for calculator in (before.savings_calculator, after.savings_calculator):
        calculator.update_baseline_peak(A_LATER_OFF_PERIOD_KW)
    assert (
        after.savings_calculator.baseline_monthly_peak
        == before.savings_calculator.baseline_monthly_peak
    )


@pytest.mark.parametrize(
    "saved_by", ["async_shutdown", "_save_thermal_predictor_immediate", "_save_dhw_state_immediate"]
)
async def test_every_save_stores_the_reference(hass, hass_storage, freezer, saved_by):
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    before.savings_calculator.update_baseline_peak(OFF_PERIOD_KW)
    before.dhw_optimizer.last_legionella_boost = SAVED_AT  # the hot-water save writes

    await getattr(before, saved_by)()
    after = await _create_coordinator(hass, entry)  # restart

    assert (after.savings_calculator.baseline_monthly_peak, _books(after)) == (
        OFF_PERIOD_KW,
        pytest.approx(STILL_TODAY),
    )


@pytest.mark.parametrize(
    ("stored_peak", "restored_peak"),
    [
        ({}, None),
        ({"off_period_peak_kw": None}, None),
        ({"off_period_peak_kw": "high"}, None),
        ({"off_period_peak_kw": 0}, None),
        ({"off_period_peak_kw": -OFF_PERIOD_KW}, None),
        ({"off_period_peak_kw": 10**400}, None),
        ({"off_period_peak_kw": sys.float_info.max}, None),
        ({"off_period_peak_kw": OFF_PERIOD_KW, "days": -2}, OFF_PERIOD_KW),
    ],
    ids=[
        "stored before the peak was",
        "none observed",
        "not a number",
        "zero",
        "below zero",
        "a peak no float holds",
        "a peak whose cost no float holds",
        "a peak beside a comparison that cannot be read",
    ],
)
async def test_the_peak_and_the_price_comparison_are_read_each_on_their_own(
    hass, hass_storage, freezer, stored_peak, restored_peak
):
    freezer.move_to(SAVED_AT)
    entry, before = await _a_run_with_books(hass)
    before.savings_calculator.update_baseline_peak(OFF_PERIOD_KW)
    await before.async_shutdown()
    block = hass_storage[STORAGE_KEY_LEARNING]["data"]["price_comparison"]
    block.pop("off_period_peak_kw", None)
    block.update(stored_peak)

    after = await _create_coordinator(hass, entry)  # restart

    books = (0.0, 0, 0.0, False) if "days" in stored_peak else STILL_TODAY
    assert (after.savings_calculator.baseline_monthly_peak, _books(after)) == (
        restored_peak,
        pytest.approx(books),
    )
