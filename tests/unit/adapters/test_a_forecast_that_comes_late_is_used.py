"""A forecast that is not there at EffektGuard's first cycle is used at the next one.

After a restart the weather entity, or its forecast, can come after the first cycle. EffektGuard then
waited 5 to 55 minutes at random before it asked again, a wait meant for a weather service that fails.
Such a service is still not asked more than that: a call can make the weather integration ask its
provider.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from homeassistant.core import SupportsResponse
from homeassistant.util import dt as dt_util

from custom_components.effektguard.adapters.weather_adapter import WeatherAdapter
from custom_components.effektguard.const import CONF_WEATHER_ENTITY, UPDATE_INTERVAL_MINUTES

WEATHER = "weather.home"
CYCLE = timedelta(minutes=UPDATE_INTERVAL_MINUTES)
A_CYCLE = datetime(2026, 1, 15, 10, 0, 10, tzinfo=timezone.utc)
LONGEST_WAIT_MINUTES = 55


@pytest.fixture(autouse=True)
def longest_wait(freezer):
    """The random wait at its longest, so that no test passes on a short one."""
    freezer.move_to(A_CYCLE)
    with patch(
        "custom_components.effektguard.adapters.weather_adapter.random.randint",
        return_value=LONGEST_WAIT_MINUTES,
    ):
        yield


@pytest.fixture
def service(hass):
    """Home Assistant's forecast service: the hours it answers with, and how often it was asked."""
    service = SimpleNamespace(hours=[], asked=0)

    async def answer(call):
        service.asked += 1
        return {WEATHER: {"forecast": service.hours}}

    hass.services.async_register(
        "weather", "get_forecasts", answer, supports_response=SupportsResponse.ONLY
    )
    return service


def _entity(hass):
    hass.states.async_set(WEATHER, "cloudy", {"temperature": 1.0})


def _hours():
    return [{"datetime": dt_util.utcnow().isoformat(), "temperature": -5.0}]


@pytest.mark.parametrize("late", ["the entity", "its forecast"])
async def test_it_is_read_at_the_next_cycle(hass, freezer, service, late):
    adapter = WeatherAdapter(hass, {CONF_WEATHER_ENTITY: WEATHER})
    for outage in ("after a restart", "later"):
        service.hours = []
        if late == "its forecast":
            _entity(hass)
        else:
            hass.states.async_remove(WEATHER)
        assert await adapter.get_forecast() is None

        freezer.tick(CYCLE)
        _entity(hass)
        service.hours = _hours()
        assert (
            await adapter.get_forecast()
        ), f"{outage}: {late} was back, and EffektGuard did not ask"
        freezer.tick(CYCLE)


@pytest.mark.parametrize("empty", [0, 1], ids=["it has it then", "it has it a cycle later"])
async def test_a_cycle_seconds_after_the_start_is_a_try_and_not_the_last(
    hass, freezer, service, empty
):
    """The first cycle runs at the start, the next at the next five minutes past: once 11 s later."""
    freezer.move_to(A_CYCLE - timedelta(seconds=11))
    adapter = WeatherAdapter(hass, {CONF_WEATHER_ENTITY: WEATHER})
    _entity(hass)
    assert await adapter.get_forecast() is None
    freezer.move_to(A_CYCLE)
    for _ in range(empty):
        assert await adapter.get_forecast() is None
        freezer.tick(CYCLE)

    service.hours = _hours()
    assert await adapter.get_forecast()


async def test_a_service_that_stays_empty_is_asked_by_two_cycles_and_then_waits(
    hass, freezer, service
):
    """And by nothing in between: a refresh of an entity, or a command, reads the forecast as well."""
    adapter = WeatherAdapter(hass, {CONF_WEATHER_ENTITY: WEATHER})
    _entity(hass)
    asked = []
    for _ in range(0, LONGEST_WAIT_MINUTES, UPDATE_INTERVAL_MINUTES):
        for _ in ("the cycle", "a refresh"):
            assert await adapter.get_forecast() is None
            freezer.tick(CYCLE / 2)
        asked.append(service.asked)

    assert asked == [1] + [2] * (len(asked) - 1)
