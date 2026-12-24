"""Switched off, or held at a forced offset, EffektGuard still reports what the house does.

The day's prices were classed only on the way to an ordinary decision, so past midnight each
quarter-hour kept yesterday's class - which hot water, still optimised under a forced offset, went
by. Whether hot water is being heated was read only while switched on: "Hot water: heating" stayed
for as long as EffektGuard was off, hours after the charge had ended.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.gespot_adapter import PriceData, QuarterPeriod
from custom_components.effektguard.adapters.nibe_adapter import NibeState
from custom_components.effektguard.const import (
    CONF_ENABLE_OPTIMIZATION,
    DOMAIN,
    MINUTES_PER_QUARTER,
    QUARTERS_PER_DAY,
    QuarterClassification,
)

MIDNIGHT = datetime(2026, 1, 16, tzinfo=timezone.utc)
NIGHT = QUARTERS_PER_DAY // 4


def _day(start: datetime, night: float, day: float) -> PriceData:
    return PriceData(
        today=[
            QuarterPeriod(start + timedelta(minutes=MINUTES_PER_QUARTER * q), price)
            for q, price in enumerate([night] * NIGHT + [day] * (QUARTERS_PER_DAY - NIGHT))
        ],
        tomorrow=[],
        has_tomorrow=False,
    )


@pytest.mark.parametrize("switched_off", [True, False], ids=["switched off", "forced offset"])
async def test_hot_water_and_price_are_read_without_a_decision(hass, freezer, switched_off):
    await hass.config.async_set_time_zone("UTC")
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    coordinator = await _create_coordinator(hass, entry)
    coordinator._write_curve_offset = AsyncMock(return_value=None)

    async def cycle(at: datetime, prices: PriceData, hot_water: bool):
        freezer.move_to(at)
        coordinator.gespot.get_prices = AsyncMock(return_value=prices)
        coordinator.nibe.get_current_state = AsyncMock(
            return_value=NibeState(
                outdoor_temp=2.0,
                indoor_temp=21.0,
                supply_temp=35.0,
                return_temp=30.0,
                degree_minutes=-100.0,
                current_offset=0.0,
                is_heating=True,
                is_hot_water=hot_water,
                timestamp=at,
                dhw_top_temp=50.0,
            )
        )
        return await coordinator._read_and_decide(apply=True)

    dear_night = _day(MIDNIGHT - timedelta(days=1), night=2.0, day=1.0)
    data = await cycle(MIDNIGHT - timedelta(minutes=30), dear_night, hot_water=True)
    assert data["dhw_status"] == "heating"

    if switched_off:
        hass.config_entries.async_update_entry(entry, data={CONF_ENABLE_OPTIMIZATION: False})
    else:
        coordinator.engine.set_manual_override(1.0, duration_minutes=NIGHT * MINUTES_PER_QUARTER)
    cheap_night = _day(MIDNIGHT, night=0.5, day=1.0)
    data = await cycle(MIDNIGHT + timedelta(minutes=30), cheap_night, hot_water=False)
    await coordinator.async_shutdown()

    assert data["dhw_status"] == "ready"
    assert data["current_classification"] is QuarterClassification.VERY_CHEAP
