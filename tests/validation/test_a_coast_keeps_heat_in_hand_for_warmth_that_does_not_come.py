"""A forecast that promises a warm afternoon can be wrong: the coast must not cost the room its floor."""

import math
from dataclasses import replace
from datetime import datetime

from custom_components.effektguard.const import MIN_OFFSET
from scripts.simulation import sim_harness as sim

DAYS = 2
FORECAST_TOO_WARM = 8.0  # °C: the afternoon the forecast promises never comes


def test_savings_keeps_its_floor_when_the_warm_afternoon_does_not_come(monkeypatch):
    house = next(h for h in sim.HOUSES if h.name == "wooden_f750")
    times, _, prices, unit = sim._synthetic_days(datetime(2026, 4, 1, tzinfo=sim.TZ), DAYS)
    for day in prices.values():
        for quarter in day:
            quarter["value"] = 100.0
    # 2 °C at night, 12 °C in the afternoon: under the house's balance point all day.
    outdoor = [7.0 + 5.0 * math.cos((t.hour - 15) * math.pi / 12) for t in times]
    weather_data = sim.WeatherData

    def too_warm(*args, **kwargs):
        weather = weather_data(*args, **kwargs)
        weather.forecast_hours = [
            replace(hour, temperature=hour.temperature + FORECAST_TOO_WARM)
            for hour in weather.forecast_hours
        ]
        return weather

    monkeypatch.setattr(sim, "WeatherData", too_warm)

    stats, _, _ = sim.simulate(
        house,
        times,
        outdoor,
        sim.PriceSource(prices, unit),
        DAYS,
        mode="savings",
        latitude=sim.STOCKHOLM_LATITUDE,
    )

    assert stats["offset_min"] == MIN_OFFSET, "the coast must run, or this shows nothing"
    assert stats["comfort_minutes_grazing"] == 0, stats["indoor_min"]
