"""Airflow Optimization, switched off, leaves the fan to the household.

The settings update returned the fan to normal on every change while the optimizer was off, so a new
target temperature ended a boost the household had started itself.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.effektguard.const import (
    CONF_ENABLE_AIRFLOW_OPTIMIZATION,
    NIBE_VENTILATION_MIN_ENHANCED_DURATION,
    SERVICE_RATE_LIMIT_MINUTES,
)
from custom_components.effektguard.optimization.airflow_optimizer import FlowDecision, FlowMode
from custom_components.effektguard.optimization.decision_engine import OptimizationDecision
from tests.unit.coordinator.test_a_read_does_not_drive_the_pump import START, _coordinator


class _House:
    """An F750's fan switch, with the pause between two writes, and the settings of EffektGuard."""

    def __init__(self, freezer, optimizer_on):
        self.freezer, self.fan, self.answers, self.during_write = freezer, False, True, None
        self.clock = {"now": START}
        self.data = {"enable_optimization": True, CONF_ENABLE_AIRFLOW_OPTIMIZATION: optimizer_on}
        self.freezer.move_to(START)
        self.restart()

    def restart(self):
        now, self.last_write = self.clock["now"], None
        self.coordinator, _, self.clock = _coordinator([])
        self.clock["now"] = now
        self.coordinator.entry.data = self.data
        self.coordinator.engine.config = {}
        self.coordinator.engine.calculate_decision = MagicMock(
            return_value=OptimizationDecision(offset=0.0, reasoning="test")
        )
        self.coordinator.nibe.is_enhanced_ventilation_active = AsyncMock(
            side_effect=lambda: self.fan if self.answers is not None else None
        )
        self.coordinator.nibe.set_enhanced_ventilation = self._write
        self.coordinator.airflow_optimizer = MagicMock()
        self.wants(False)

    async def _write(self, on, *, force_write=False):
        now = self.clock["now"]
        pause = timedelta(minutes=SERVICE_RATE_LIMIT_MINUTES)
        if not self.answers or (
            not force_write and self.last_write and now - self.last_write < pause
        ):
            return False
        self.fan, self.last_write = on, now
        if self.during_write:
            step, self.during_write = self.during_write, None
            await step()
        return True

    def wants(self, boost):
        self.coordinator.airflow_optimizer.evaluate_from_nibe.return_value = FlowDecision(
            mode=FlowMode.ENHANCED if boost else FlowMode.STANDARD,
            duration_minutes=NIBE_VENTILATION_MIN_ENHANCED_DURATION,
            expected_gain_kw=0.0,
            reason="test",
        )

    async def optimizer(self, on):
        self.data[CONF_ENABLE_AIRFLOW_OPTIMIZATION] = on
        await self.coordinator.async_update_config(dict(self.data))

    async def another_setting(self):
        await self.coordinator.async_update_config(dict(self.data))

    async def cycle(self, *, boost=False, minutes=SERVICE_RATE_LIMIT_MINUTES):
        self.clock["now"] += timedelta(minutes=minutes)
        self.freezer.move_to(self.clock["now"])
        self.wants(boost)
        await self.coordinator._drive_the_pump()


@pytest.mark.parametrize("switched_off", ["at rest", "during its own boost", "before a restart"])
async def test_a_boost_of_the_households_own_stays_on(freezer, switched_off):
    house = _House(freezer, optimizer_on=switched_off != "before a restart")
    for _ in range(2):  # the second one is after the pause between two writes
        await house.cycle(boost=switched_off == "during its own boost")
    if switched_off != "before a restart":
        await house.optimizer(False)
    assert house.fan is False

    house.fan = True
    await house.cycle()
    await house.another_setting()

    assert house.fan is True


async def test_the_optimizers_own_boost_ends_when_it_is_switched_off(freezer):
    """Within the pause between two writes to the fan, at the next setting change after it."""
    house = _House(freezer, optimizer_on=True)
    await house.cycle(boost=True)
    await house.optimizer(False)
    await house.cycle()
    assert house.fan is True

    await house.another_setting()
    assert house.fan is False


async def test_a_boost_from_while_the_optimizer_was_on_ends_with_it(freezer):
    house = _House(freezer, optimizer_on=False)
    await house.cycle()
    await house.optimizer(True)
    house.fan = True

    await house.optimizer(False)
    assert house.fan is False


@pytest.mark.parametrize("answers", [False, None], ids=["refused", "the switch is away"])
@pytest.mark.parametrize("restarted", [False, True])
async def test_a_stop_that_failed_is_tried_at_the_next_change(freezer, answers, restarted):
    house = _House(freezer, optimizer_on=True)
    await house.cycle(boost=True)
    await house.cycle(boost=True)
    house.answers = answers
    await house.optimizer(False)
    await house.cycle()
    assert house.fan is True

    house.answers = True
    if restarted:
        house.restart()
    await house.another_setting()

    assert house.fan is False


async def test_a_boost_started_while_the_pump_answers_the_stop_is_the_households(freezer):
    """Another setting change has seen the fan at normal before it."""
    house = _House(freezer, optimizer_on=True)
    await house.cycle(boost=True)
    await house.cycle(boost=True)

    async def another_setting_and_a_boost():
        await house.another_setting()
        house.fan = True

    house.during_write = another_setting_and_a_boost
    await house.optimizer(False)

    await house.cycle()
    await house.another_setting()
    assert house.fan is True


async def test_a_boost_that_starts_as_the_optimizer_is_switched_off_is_not_the_households(freezer):
    house = _House(freezer, optimizer_on=True)

    async def switched_off_meanwhile():
        house.fan = False  # not yet, as the settings update sees it
        await house.optimizer(False)
        house.fan = True

    house.during_write = switched_off_meanwhile
    await house.cycle(boost=True)
    await house.cycle()
    assert house.fan is True

    await house.another_setting()
    assert house.fan is False


async def test_switched_on_again_before_the_pump_has_answered(freezer):
    """The optimizer is on, so switching it off returns the fan to normal, whoever boosted it."""
    house = _House(freezer, optimizer_on=True)
    await house.cycle(boost=True)
    await house.cycle(boost=True)

    house.during_write = lambda: house.optimizer(True)
    await house.optimizer(False)
    await house.cycle()
    house.fan = True

    await house.optimizer(False)
    assert house.fan is False


async def test_an_earlier_stop_does_not_settle_a_later_one(freezer):
    """On, boosted and off again before the pump has answered the first, and it refuses the second."""
    house = _House(freezer, optimizer_on=True)
    await house.cycle(boost=True)
    await house.cycle(boost=True)

    async def on_and_off_again():
        await house.optimizer(True)
        house.fan, house.answers = True, False
        await house.optimizer(False)
        house.answers = True

    house.during_write = on_and_off_again
    await house.optimizer(False)
    await house.cycle()

    await house.another_setting()
    assert house.fan is False
