"""The decision is told while a hot-water boost is on, and when it went off.

While the boost entity reads on the weather vote stands down, and for DHW_WEATHER_COOLDOWN_MINUTES
after it went off: the supply may be reading the charging temperature. With the pump's own hot-water
priority silent, the boost entity is all that says so: a lux switch, the helper that stands in for
one, or an S-series' More hot water. No test failed with that read replaced by False (2026-12-02).
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.const import STATE_OFF, STATE_ON

from custom_components.effektguard.adapters.base import PumpState
from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter
from custom_components.effektguard.const import CONF_NIBE_TEMP_LUX_ENTITY, UPDATE_INTERVAL_MINUTES
from custom_components.effektguard.coordinator import EffektGuardCoordinator
from custom_components.effektguard.optimization.decision_engine import OptimizationDecision
from custom_components.effektguard.optimization.effect_layer import EffectManager

START = datetime(2026, 1, 15, 10, 0, 10, tzinfo=timezone.utc)
CYCLE = timedelta(minutes=UPDATE_INTERVAL_MINUTES)


@pytest.mark.parametrize(
    ("boost", "on", "off"),
    [
        ("switch.temporary_lux_50004", STATE_ON, STATE_OFF),
        ("input_boolean.hot_water_boost", STATE_ON, STATE_OFF),
        ("number.more_hot_water_40698", "1.0", "0.0"),
    ],
    ids=["a lux switch", "a helper", "More hot water"],
)
async def test_the_decision_is_told_while_the_boost_is_on_and_when_it_went_off(
    freezer, boost, on, off
):
    hass = MagicMock()
    hass.config.latitude = 55.6
    hass.async_add_executor_job = AsyncMock(side_effect=lambda func, *args: func(*args))
    entity = MagicMock()
    hass.states.get = MagicMock(
        side_effect=lambda entity_id: entity if entity_id == boost else None
    )
    pump = PumpState(
        outdoor_temp=5.0,
        indoor_temp=21.0,
        supply_temp=35.0,
        return_temp=30.0,
        degree_minutes=-100.0,
        current_offset=0.0,
        is_heating=True,
        is_hot_water=False,
        timestamp=START,
    )
    nibe = NibeAdapter(hass, {})
    nibe.get_current_state = AsyncMock(return_value=pump)
    nibe.is_enhanced_ventilation_active = AsyncMock(return_value=None)
    engine = MagicMock()
    engine.calculate_decision = MagicMock(
        return_value=OptimizationDecision(offset=0.0, reasoning="t", layers=[])
    )
    effect = EffectManager(hass)
    effect.async_save = AsyncMock()
    coordinator = EffektGuardCoordinator(
        hass,
        nibe,
        MagicMock(get_prices=AsyncMock(return_value=None)),
        MagicMock(get_forecast=AsyncMock(return_value=None)),
        engine,
        effect,
        MagicMock(data={CONF_NIBE_TEMP_LUX_ENTITY: boost}, options={}),
    )
    coordinator._record_learning_observations = AsyncMock()
    coordinator._schedule_aligned_refresh = MagicMock()

    for cycle, reading in enumerate((off, on, off)):
        freezer.move_to(START + cycle * CYCLE)
        entity.state = reading
        await coordinator._async_update_data()

    # calculate_decision's sixth and seventh arguments: hot water is heating, and when it stopped
    told = [(call.args[5], call.args[6]) for call in engine.calculate_decision.call_args_list]
    assert told == [(False, None), (True, None), (False, START + 2 * CYCLE)], (
        f"with {boost} reading {off}, {on}, {off} the decision was told (heating, when it stopped) "
        f"{told}"
    )
