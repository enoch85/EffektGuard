"""Which user actions actually tear the entry down - the two facts the shutdown guards depend on.

An options change calls the update listener, which HOT-RELOADS (`async_update_config`): the entry
stays loaded, so the shutdown guards must NOT fire on it and the entities must be re-rendered
(`async_update_listeners`) since they are views of the entry.

What DOES unload the entry: the reconfigure flow (changing entity selections - power meter, weather,
pump model), which schedules a full reload; plus manual
reload and removal. A restart does not - Home Assistant stops without unloading entries - so the
coordinator's shutdown also runs from a stop listener
(tests/unit/test_a_restart_runs_the_shutdown_an_unload_runs.py). The reconfigure case is exactly
when a stray write from the old coordinator would land, which is the defect the shutdown guards
close.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import async_reload_entry
from custom_components.effektguard.const import CONF_WEATHER_ENTITY, DOMAIN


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
    entry.data = {"target_indoor_temp": 21.0}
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


async def test_the_reconfigure_flow_is_the_one_that_reloads(hass, caplog):
    """And it is a real user action: swapping the power meter or the weather entity.

    Once, and without Home Assistant asking the user to report a bug: it does when an entry with an
    update listener is reloaded by `async_update_reload_and_abort`.
    """

    set_up_with = []

    async def setup(hass, entry):
        set_up_with.append(entry.data[CONF_WEATHER_ENTITY])
        entry.async_on_unload(entry.add_update_listener(AsyncMock()))
        return True

    entry = MockConfigEntry(domain=DOMAIN, data={CONF_WEATHER_ENTITY: "weather.old"})
    entry.add_to_hass(hass)
    with (
        patch("custom_components.effektguard.async_setup_entry", side_effect=setup),
        patch("custom_components.effektguard.async_unload_entry", return_value=True) as unload,
    ):
        await hass.config_entries.async_setup(entry.entry_id)
        flow = await entry.start_reconfigure_flow(hass)
        result = await hass.config_entries.flow.async_configure(
            flow["flow_id"], {CONF_WEATHER_ENTITY: "weather.new"}
        )
        await hass.async_block_till_done()

    assert result["reason"] == "reconfigure_successful"
    unload.assert_called_once()
    assert set_up_with == ["weather.old", "weather.new"]
    assert "update listener" not in caplog.text
