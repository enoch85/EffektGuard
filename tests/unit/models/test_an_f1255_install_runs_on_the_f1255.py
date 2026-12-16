"""An install set up for an F1255 runs on the F1255's profile.

A model id the registry does not know falls back to the F750, an exhaust-air pump, with only a log
warning. An F1255 owner would then be optimised as an air-source pump without being told.
"""

from __future__ import annotations

from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.const import CONF_HEAT_PUMP_MODEL, DOMAIN


async def test_an_f1255_install_runs_on_the_f1255_profile(hass):
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_HEAT_PUMP_MODEL: "nibe_f1255"})
    entry.add_to_hass(hass)

    coordinator = await _create_coordinator(hass, entry)

    assert coordinator.heat_pump_model.model_name == "F1255"
    assert coordinator.engine.heat_pump_model.model_name == "F1255"
