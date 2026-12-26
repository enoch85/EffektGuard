"""Which user actions actually tear the entry down - the two facts the shutdown guards depend on.

An options change calls the update listener, which HOT-RELOADS (`async_update_config`): the entry
stays loaded, so the shutdown guards must NOT fire on it and the entities must be re-rendered
(`async_update_listeners`) since they are views of the entry.

What DOES unload the entry: the reconfigure flow (changing entity selections - power meter, weather,
pump model), which the same listener answers with a full reload; plus manual reload and removal. A
restart does not - Home Assistant stops without unloading entries - so the coordinator's shutdown
also runs from a stop listener
(tests/unit/test_a_restart_runs_the_shutdown_an_unload_runs.py). The reconfigure case is exactly
when a stray write from the old coordinator would land, which is the defect the shutdown guards
close.
"""

from __future__ import annotations

from itertools import product
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.helpers.update_coordinator import UpdateFailed
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import async_reload_entry
from custom_components.effektguard.const import (
    CONF_HEAT_PUMP_MODEL,
    CONF_INDOOR_TEMP_METHOD,
    CONF_TOLERANCE,
    CONF_WEATHER_ENTITY,
    DEFAULT_HEAT_PUMP_MODEL,
    DEFAULT_INDOOR_TEMP_METHOD,
    DOMAIN,
)
from custom_components.effektguard.coordinator import EffektGuardCoordinator
from custom_components.effektguard.switch import SWITCHES


@pytest.mark.asyncio
async def test_changing_an_option_hot_reloads_and_does_not_unload():
    """The listener that fires on an options change must not tear the entry down."""
    hass = MagicMock()
    hass.config_entries.async_reload = AsyncMock()
    hass.config_entries.async_unload = AsyncMock()

    coordinator = MagicMock()
    coordinator.async_update_config = AsyncMock()

    entry = MagicMock()
    entry.entry_id = "entry_1"
    entry.data = coordinator.data_at_setup = {"target_indoor_temp": 21.0}
    entry.options = {"thermal_mass": 1.8}
    hass.data = {DOMAIN: {"entry_1": coordinator}}

    await async_reload_entry(hass, entry)

    coordinator.async_update_config.assert_awaited_once()
    applied = coordinator.async_update_config.await_args.args[0]
    assert applied["thermal_mass"] == 1.8, "the changed option must actually reach the coordinator"

    assert hass.config_entries.async_reload.await_count == 0, (
        "changing an option tore the entry down. This integration hot-reloads on purpose - it is "
        "what preserves the startup grace period, the entities, and the accumulated learning state. "
        "If this ever becomes a real reload, every comment that says an options change does NOT "
        "unload becomes wrong, and the shutdown guards start firing on an ordinary settings change."
    )
    assert hass.config_entries.async_unload.await_count == 0


@pytest.mark.asyncio
async def test_the_entities_are_told_when_the_entry_changes():
    """Hot-reloading the config must re-render the entities that are VIEWS of it.

    Switches read `entry.data` in `is_on` and the thermostat's `hvac_mode` reads the same
    `enable_optimization` key, but a view only updates when told to. Without
    `async_update_listeners`, the switch kept displaying its old value until the next aligned refresh.
    """
    hass = MagicMock()
    coordinator = MagicMock()
    coordinator.async_update_config = AsyncMock()

    entry = MagicMock()
    entry.entry_id = "entry_1"
    entry.data = {"enable_optimization": False}
    entry.options = {}
    hass.data = {DOMAIN: {"entry_1": coordinator}}

    await async_reload_entry(hass, entry)

    coordinator.async_update_listeners.assert_called_once_with()


@pytest.fixture
async def reloads(hass):
    """EffektGuard set up without a pump, and how often it has been set up again since."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_WEATHER_ENTITY: "weather.old",
            CONF_HEAT_PUMP_MODEL: DEFAULT_HEAT_PUMP_MODEL,
            CONF_INDOOR_TEMP_METHOD: DEFAULT_INDOOR_TEMP_METHOD,
        },
    )
    entry.add_to_hass(hass)
    setups = []

    async def set_up(coordinator):
        setups.append(coordinator)

    with patch.object(
        EffektGuardCoordinator,
        "async_config_entry_first_refresh",
        autospec=True,
        side_effect=set_up,
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        yield entry, lambda: len(setups) - 1
        await hass.config_entries.async_unload(entry.entry_id)


async def _choose_weather(hass, entry, weather):
    flow = await entry.start_reconfigure_flow(hass)
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"], {CONF_WEATHER_ENTITY: weather}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"


def _weather_read(hass, entry):
    return hass.data[DOMAIN][entry.entry_id].weather._weather_entity


async def test_reconfigure_reloads_the_entry_once_for_other_entities(hass, reloads, caplog):
    """And not at all when nothing else is chosen: a field left empty is stored as empty.

    Without Home Assistant's request for a bug report, which it logs when a flow reloads an entry
    that has an update listener.
    """
    entry, reloaded = reloads

    await _choose_weather(hass, entry, "weather.old")
    assert reloaded() == 0

    await _choose_weather(hass, entry, "weather.new")
    assert reloaded() == 1
    assert _weather_read(hass, entry) == "weather.new"
    assert "update listener" not in caplog.text


@pytest.mark.parametrize(
    ("key", "chosen"),
    [
        (CONF_WEATHER_ENTITY, "weather.new"),
        (CONF_WEATHER_ENTITY, None),
        (CONF_HEAT_PUMP_MODEL, "nibe_f1155"),
        (CONF_INDOOR_TEMP_METHOD, "median"),
    ],
)
async def test_the_listener_is_what_reloads(hass, reloads, key, chosen):
    """Whoever writes the choice: a running setup keeps what it was built from. None: taken out."""
    entry, reloaded = reloads
    data = {**entry.data, key: chosen}
    if chosen is None:
        del data[key]

    hass.config_entries.async_update_entry(entry, data=data)
    await hass.async_block_till_done()

    assert reloaded() == 1
    assert hass.data[DOMAIN][entry.entry_id].data_at_setup.get(key) == chosen
    assert _weather_read(hass, entry) == data.get(CONF_WEATHER_ENTITY)


async def test_a_setting_or_a_switch_does_not_reload_the_entry(hass, reloads):
    """The switches write their flags into entry.data, next to the entities."""
    entry, reloaded = reloads

    hass.config_entries.async_update_entry(entry, options={CONF_TOLERANCE: 1.5})
    for description, on in product(SWITCHES, (True, False)):
        hass.config_entries.async_update_entry(
            entry, data={**entry.data, description.config_key: on}
        )
    await hass.async_block_till_done()

    assert reloaded() == 0
    assert hass.data[DOMAIN][entry.entry_id].engine.tolerance == 1.5


async def test_other_entities_set_up_an_entry_whose_setup_failed(hass):
    """No setup, no listener: the flow asks for the reload itself, or nothing would."""
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_WEATHER_ENTITY: "weather.old"})
    entry.add_to_hass(hass)
    with patch.object(
        EffektGuardCoordinator, "async_config_entry_first_refresh", side_effect=[UpdateFailed, None]
    ):
        assert not await hass.config_entries.async_setup(entry.entry_id)

        await _choose_weather(hass, entry, "weather.new")

        assert entry.state is ConfigEntryState.LOADED
        assert _weather_read(hass, entry) == "weather.new"
        await hass.config_entries.async_unload(entry.entry_id)
