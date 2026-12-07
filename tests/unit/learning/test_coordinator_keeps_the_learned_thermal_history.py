"""The production save/restart path preserves the hourly history the room forecast is fitted on."""

from types import SimpleNamespace

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.const import (
    CONF_INSULATION_QUALITY,
    CONF_THERMAL_MASS,
    DOMAIN,
)
from tests.unit.learning.test_the_room_forecast_learns_from_what_the_pump_held import (
    HOURS,
    a_house_with_varied_heating,
)

MASS = 1.8
INSULATION = 0.7


async def test_a_restart_keeps_the_history_and_the_forecast_fitted_on_it(
    hass, hass_storage, freezer
):
    history = a_house_with_varied_heating().observations
    last = history[-1].timestamp
    freezer.move_to(last)
    options = {CONF_THERMAL_MASS: MASS, CONF_INSULATION_QUALITY: INSULATION}
    entry = MockConfigEntry(domain=DOMAIN, data={}, options=options)
    entry.add_to_hass(hass)
    source = await _create_coordinator(hass, entry)
    source.adaptive_learning.observations.extend(history)
    before = source.adaptive_learning.forecast(HOURS)
    assert before is not None
    await source._save_learned_data(
        source.adaptive_learning, source.thermal_predictor, source.weather_learner
    )

    restored_entry = MockConfigEntry(domain=DOMAIN, data={}, options=options)
    restored_entry.add_to_hass(hass)
    restored = await _create_coordinator(hass, restored_entry)

    assert restored.adaptive_learning.forecast(HOURS) == before
    assert list(restored.adaptive_learning.observations) == list(history)
    assert restored.engine.thermal is restored.adaptive_learning
    assert restored.engine.thermal.thermal_mass == MASS
    assert restored.engine.thermal.insulation_quality == pytest.approx(INSULATION)
    assert restored._last_learning_observation == last
    await restored._record_learning_observations(
        SimpleNamespace(
            timestamp=last,
            indoor_temp=21.0,
            outdoor_temp=-5.0,
            flow_temp=35.0,
            degree_minutes=-200.0,
        ),
        None,
        0.0,
    )
    assert list(restored.adaptive_learning.observations) == list(history)
