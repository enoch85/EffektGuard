"""The thermostat is added while the pump is still starting, and follows it once it answers.

Until the pump's entities answer, the coordinator publishes its startup data - no decision, no
reading - and Home Assistant adds the platforms on it. The climate entity read the decision's
reasoning from that data, so adding it raised AttributeError and the thermostat was never added
(production, 2026-10-19 21:32, an HA start before myUplink had loaded; EG-01 of the 2026-10-20 log
investigation). Home Assistant's own entity platform adds it here, as at a restart.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.helpers.update_coordinator import UpdateFailed
from pytest_homeassistant.common import (
    MockConfigEntry,
    MockEntityPlatform,
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.effektguard.climate import EffektGuardClimate
from custom_components.effektguard.const import CONF_NIBE_ENTITY, DOMAIN
from custom_components.effektguard.coordinator import EffektGuardCoordinator
from custom_components.effektguard.optimization.decision_engine import OptimizationDecision


async def test_the_thermostat_is_added_on_the_startup_data_and_follows_the_pump(hass):
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={})
    entry.add_to_hass(hass)
    nibe = MagicMock()
    nibe.get_current_state = AsyncMock(side_effect=UpdateFailed("required sensors unreadable"))
    coordinator = EffektGuardCoordinator(
        hass, nibe, MagicMock(), MagicMock(), MagicMock(), MagicMock(), entry
    )
    coordinator.data = await coordinator._async_update_data()
    coordinator._unsub_aligned_refresh()  # the retry it arms is not under test
    assert coordinator.data["startup_pending"] is True

    platform = MockEntityPlatform(hass, domain="climate", platform_name=DOMAIN)
    platform.config_entry = entry
    await platform.async_add_entities([EffektGuardClimate(coordinator, entry)])

    added = hass.states.get("climate.effektguard")
    assert added is not None, "Home Assistant could not add the thermostat on the startup data"
    assert added.state == "heat"
    assert added.attributes["current_temperature"] is None

    # The pump answers. The entity added at startup follows the coordinator, no reload.
    pump = SimpleNamespace(
        indoor_temp=21.3, outdoor_temp=-3.2, supply_temp=35.8, degree_minutes=-150
    )
    coordinator.async_set_updated_data(
        {"nibe": pump, "decision": OptimizationDecision(offset=1.0, reasoning="answered")}
    )

    following = hass.states.get("climate.effektguard")
    assert following.attributes["current_temperature"] == 21.3
    assert following.attributes["optimization_reasoning"] == "answered"


@pytest.mark.parametrize("then", ["it answers", "it takes OFF"])
async def test_the_offset_is_unknown_until_there_is_one(hass, freezer, then):
    """It said 0.0, so a start drew a jump in the chart of a pump that held -3 all the time."""
    freezer.move_to(datetime(2026, 1, 15, 10, 0, 40, tzinfo=timezone.utc))
    offset, shown = "number.f750_heat_offset_s1_47011", "sensor.effektguard_current_offset"
    hass.states.async_set(offset, "-3", {"min": -10, "max": 10, "step": 1})
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_NIBE_ENTITY: offset})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(shown).state == "unknown"
    assert hass.data[DOMAIN][entry.entry_id].data["offset"] is None

    async_mock_service(hass, "number", "set_value")
    if then == "it answers":
        celsius = {"unit_of_measurement": "°C", "device_class": "temperature"}
        hass.states.async_set("sensor.f750_outdoor_temp_bt1_40004", "-2.0", celsius)
        hass.states.async_set("sensor.f750_supply_temp_bt25_40071", "35.0", celsius)
        hass.states.async_set("sensor.f750_degree_minutes_40940", "-150")
        freezer.tick(timedelta(minutes=5))
        async_fire_time_changed(hass, freezer.time_to_freeze.replace(tzinfo=timezone.utc))
    else:
        off = {"entity_id": "climate.effektguard", "hvac_mode": "off"}
        await hass.services.async_call("climate", "set_hvac_mode", off, blocking=True)
        await hass.data[DOMAIN][entry.entry_id].async_refresh()  # Still no answer
        assert hass.data[DOMAIN][entry.entry_id].data["offset"] == 0.0
    await hass.async_block_till_done()

    assert hass.states.get(shown).state == ("-3.0" if then == "it answers" else "0.0")
    await hass.config_entries.async_unload(entry.entry_id)
