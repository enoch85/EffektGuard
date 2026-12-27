"""The volatility gate compares with what the pump took, not with what was asked or held before.

OFF writes 0 past the gate, which went on comparing with the offset before it. The engine asked for 0
after ON, the gate held that back as a reversal, and the pump got the old offset again. The same when
OFF was refused after the offset was written. And a write that the entity's own limit cut short left
the gate with what the pump held before it, so the next reversal went through at once.
"""

from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.effektguard.optimization.decision_engine import OptimizationDecision
from tests.unit.coordinator.test_a_read_does_not_drive_the_pump import _coordinator

COAST = -3.0


def _switchable(proposals, *, fan_stops=True, **kwargs):
    """The coordinator and the pump, and what OFF and ON need besides."""
    coordinator, pump, clock = _coordinator(proposals, **kwargs)
    coordinator.hass.config_entries.async_update_entry = lambda entry, data: setattr(
        entry, "data", data
    )
    coordinator._end_our_fan_boost = AsyncMock(return_value=fan_stops)
    return coordinator, pump, clock


@pytest.mark.parametrize("refused", [False, True], ids=["off and on", "off is refused"])
async def test_the_next_cycle_keeps_what_the_engine_asks_for(refused):
    coordinator, pump, clock = _switchable([COAST, 0.0, 0.0], fan_stops=not refused)
    await coordinator._drive_the_pump()
    assert pump["offset"] == COAST

    clock["now"] += timedelta(minutes=1)
    if refused:
        with pytest.raises(HomeAssistantError):
            await coordinator.set_optimization_enabled(False)
    else:
        await coordinator.set_optimization_enabled(False)
        await coordinator.set_optimization_enabled(True)
    clock["now"] += timedelta(minutes=4)
    data = await coordinator._drive_the_pump()

    assert pump["offset"] == 0, data["decision"].reasoning


async def test_the_gate_compares_with_what_the_pump_took():
    """An offset entity that ends at -1 takes -1 for OFF's 0."""
    coordinator, _, _ = _switchable([COAST])
    await coordinator._drive_the_pump()
    coordinator.nibe.set_curve_offset = AsyncMock(return_value=-1)

    with pytest.raises(HomeAssistantError):
        await coordinator.set_optimization_enabled(False)

    assert coordinator._offset_volatility_tracker.last_offset == -1


async def test_a_write_that_fails_leaves_the_offset_before_it():
    coordinator, pump, clock = _switchable([COAST, 0.0])
    await coordinator._drive_the_pump()
    clock["now"] += timedelta(minutes=50)
    coordinator.nibe.holds = lambda offset: int(offset) == pump["offset"]
    coordinator.nibe.set_curve_offset.side_effect = HomeAssistantError("no answer")

    await coordinator._drive_the_pump()

    assert coordinator._offset_volatility_tracker.last_offset == COAST


@pytest.mark.parametrize(
    "held, command, limits, minutes, asked, taken",
    [
        (0.0, 10.0, (-10, 3), 5, -5.0, 3),
        (0.0, 10.0, (-10, 3), 5, 2.0, 2),
        (0.0, 10.0, (-10, 3), 45, 0.0, 0),
        (3.0, -5.0, (0, 10), 5, 0.0, 0),
    ],
    ids=["a reversal waits", "one step does not", "45 minutes, no longer", "cut short at zero"],
)
async def test_a_write_cut_short_by_the_entity_counts_as_what_the_pump_took(
    held, command, limits, minutes, asked, taken
):
    """+10 is +3 on an entity that ends there. The time counts from the decision, not from when a slow
    service has answered."""
    coordinator, pump, clock = _switchable([])
    coordinator.nibe.holds = lambda offset: int(offset) == pump["offset"]

    async def write_within_the_limits(offset, **_):
        clock["now"] += timedelta(seconds=4)
        pump["offset"] = max(limits[0], min(int(offset), limits[1]))
        return pump["offset"]

    coordinator.nibe.set_curve_offset.side_effect = write_within_the_limits
    coordinator.engine.calculate_decision.side_effect = [
        OptimizationDecision(offset=held, reasoning="engine"),
        OptimizationDecision(offset=command, reasoning="command", is_manual_override=True),
        OptimizationDecision(offset=asked, reasoning="engine"),
    ]
    await coordinator._drive_the_pump()  # The start-up ends
    decided = clock["now"] = clock["now"] + timedelta(minutes=5)
    await coordinator.async_apply_manual_override(command, 0)
    assert pump["offset"] == max(limits[0], min(command, limits[1]))

    clock["now"] = decided + timedelta(minutes=minutes)
    await coordinator._drive_the_pump()

    assert pump["offset"] == taken
