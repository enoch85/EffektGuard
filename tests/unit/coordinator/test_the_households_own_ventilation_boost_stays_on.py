"""EffektGuard ends the fan boost it started, and no other.

It did not know whose a boost was. A control cycle, switching Airflow Optimization off, switching
EffektGuard off and unloading it all returned the fan to normal, whoever had boosted it - and its own
boost stayed on when a stop fell inside the pause between two writes, or Home Assistant stopped.
"""

from datetime import timedelta
from unittest.mock import MagicMock

import pytest
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE
from homeassistant.exceptions import HomeAssistantError

from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter
from custom_components.effektguard.const import (
    CONF_ENABLE_AIRFLOW_OPTIMIZATION,
    NIBE_VENTILATION_MIN_ENHANCED_DURATION,
    NIBE_VENTILATION_MIN_REST_DURATION,
    UPDATE_INTERVAL_MINUTES,
)
from custom_components.effektguard.optimization.airflow_optimizer import FlowDecision, FlowMode
from custom_components.effektguard.optimization.decision_engine import OptimizationDecision
from tests.unit.coordinator.test_a_read_does_not_drive_the_pump import START, _coordinator

FAN = "switch.f750_increased_ventilation"


class _House:
    """An F750's fan switch, and the EffektGuard that drives it through the real adapter."""

    def __init__(self, hass, freezer):
        self.hass, self.freezer, self.now = hass, freezer, START
        self.refuses, self.shows_late, self.during_write = False, False, None
        self.taken = []  # The writes the pump has taken
        self.data = {"enable_optimization": True, CONF_ENABLE_AIRFLOW_OPTIMIZATION: True}
        self.shows(STATE_OFF)
        for service in ("turn_on", "turn_off"):
            hass.services.async_register("switch", service, self._pump)
        freezer.move_to(START)
        self.start()

    def start(self):
        self.coordinator, _, self.clock = _coordinator([])
        self.coordinator.hass = self.hass
        self.coordinator.entry.data = self.data
        self.coordinator.engine.config = {}
        self.coordinator.engine.calculate_decision = MagicMock(
            return_value=OptimizationDecision(offset=0.0, reasoning="test")
        )
        adapter = NibeAdapter(self.hass, {})
        adapter.entity_cache["increased_ventilation"] = FAN
        adapter.get_current_state = self.coordinator.nibe.get_current_state
        adapter.set_curve_offset = self.coordinator.nibe.set_curve_offset
        self.coordinator.nibe = adapter
        self.coordinator.airflow_optimizer = MagicMock()

    async def _pump(self, call):
        if self.during_write:
            step, self.during_write = self.during_write, None
            self.hass.async_create_task(step())
        if self.refuses:
            raise HomeAssistantError("no answer")
        self.taken.append(call.service)
        if not self.shows_late:
            self.shows(STATE_ON if call.service == "turn_on" else STATE_OFF)

    def shows(self, state):
        self.hass.states.async_set(FAN, state)

    @property
    def boosted(self):
        return self.hass.states.is_state(FAN, STATE_ON)

    async def household_boosts(self):
        """Off first, as it is between two control cycles if the boost before was EffektGuard's."""
        self.shows(STATE_OFF)
        await self.hass.async_block_till_done()
        self.shows(STATE_ON)

    async def cycle(self, *, boost=False, minutes=UPDATE_INTERVAL_MINUTES):
        self.now += timedelta(minutes=minutes)
        self.clock["now"] = self.now
        self.freezer.move_to(self.now)
        self.coordinator.airflow_optimizer.evaluate_from_nibe.return_value = FlowDecision(
            mode=FlowMode.ENHANCED if boost else FlowMode.STANDARD,
            duration_minutes=NIBE_VENTILATION_MIN_ENHANCED_DURATION,
            expected_gain_kw=0.0,
            reason="test",
        )
        await self.coordinator._drive_the_pump()
        await self.hass.async_block_till_done()

    async def past_the_shortest_boost(self):
        await self.cycle(minutes=NIBE_VENTILATION_MIN_ENHANCED_DURATION)

    async def airflow_off(self):
        self.data[CONF_ENABLE_AIRFLOW_OPTIMIZATION] = False
        await self.coordinator.async_update_config(dict(self.data))

    async def effektguard_off(self):
        assert await self.coordinator._put_the_pump_back_on_its_curve() is None

    async def unload(self):
        await self.coordinator.async_hand_the_pump_back()
        await self.coordinator.async_shutdown()

    async def home_assistant_stops(self):
        await self.coordinator.async_shutdown()


@pytest.fixture
def house(hass, freezer):
    return _House(hass, freezer)


ANY_TIME = [
    "past_the_shortest_boost",
    "airflow_off",
    "effektguard_off",
    "unload",
    "home_assistant_stops",
]


@pytest.mark.parametrize("what", ANY_TIME)
@pytest.mark.parametrize("before", ["at rest", "its own boost", "a restart"])
async def test_a_boost_the_household_turned_on_stays_on(house, before, what):
    await house.cycle(boost=before == "its own boost")
    await house.household_boosts()
    if before == "a restart":
        house.start()
    started = list(house.taken)

    await getattr(house, what)()

    assert house.boosted
    assert house.taken == started


@pytest.mark.parametrize("what", ANY_TIME)
@pytest.mark.parametrize("since", ["the switch shows it", "it shows late", "it was away"])
async def test_a_boost_effektguard_started_ends(hass, house, since, what):
    """Inside the pause between two writes too, and before the switch shows the boost."""
    house.shows_late = since == "it shows late"
    await house.cycle(boost=True)
    if since == "it was away":
        house.shows(STATE_UNAVAILABLE)
        await hass.async_block_till_done()
        house.shows(STATE_ON)

    await getattr(house, what)()

    assert house.taken == ["turn_on", "turn_off"]


async def test_a_stop_the_pump_refused_is_tried_again_at_the_next_cycle(house, caplog):
    """And the log does not say that the fan was stopped."""
    await house.cycle(boost=True)
    house.refuses = True
    caplog.clear()
    with caplog.at_level("INFO"):
        await house.airflow_off()
    assert house.boosted
    assert not [
        r for r in caplog.records if r.levelname == "INFO" and "ventilation" in r.message.lower()
    ]

    house.refuses = False
    await house.cycle()
    assert not house.boosted


async def test_switched_off_while_the_boost_is_starting(house):
    """The stop goes to the pump after the start, not beside it."""
    house.during_write = house.airflow_off
    await house.cycle(boost=True)
    assert house.taken == ["turn_on", "turn_off"]


async def test_a_start_the_pump_refused_is_no_boost_of_effektguards(house):
    house.refuses = True
    await house.cycle(boost=True)
    house.refuses = False
    house.shows(STATE_ON)

    await house.airflow_off()
    assert house.boosted


async def test_a_start_refused_the_second_time_leaves_the_first_one_ours(house):
    """The switch does not show the first yet, and the pause between two writes refuses the second."""
    house.shows_late = True
    await house.cycle(boost=True)
    await house.cycle(boost=True, minutes=1)

    await house.airflow_off()
    assert house.taken == ["turn_on", "turn_off"]


async def test_the_shortest_boost_counts_from_the_last_start(house):
    """The first one ended at the pump before the switch showed it."""
    house.shows_late = True
    await house.cycle(boost=True)
    house.shows_late = False
    await house.cycle(boost=True)

    await house.cycle(minutes=NIBE_VENTILATION_MIN_ENHANCED_DURATION - UPDATE_INTERVAL_MINUTES)
    assert house.boosted


@pytest.mark.parametrize("second_start", ["taken", "refused"])
async def test_an_off_reading_during_a_start_ends_the_claim(house, second_start):
    """The switch does not show the first start yet. It looks the same if the household stopped it."""
    house.shows_late = True
    await house.cycle(boost=True)

    async def reads_off():
        house.shows(STATE_UNAVAILABLE)
        house.shows(STATE_OFF)

    house.during_write, house.refuses = reads_off, second_start == "refused"
    await house.cycle(boost=True)
    house.refuses = False
    house.shows(STATE_ON)

    await house.airflow_off()
    assert house.boosted
    assert "turn_off" not in house.taken


@pytest.mark.parametrize("while_it_starts", [False, True])
async def test_a_boost_the_household_turned_off_is_not_started_again_at_once(
    house, while_it_starts
):
    """The fan rests as long as after EffektGuard's own stop. It came back at the next cycle."""

    async def household_stops():
        house.shows(STATE_ON)
        house.shows(STATE_OFF)
        await house.hass.async_block_till_done()

    if while_it_starts:
        house.shows_late, house.during_write = True, household_stops
        await house.cycle(boost=True)
    else:
        await house.cycle(boost=True)
        await house.cycle(boost=True, minutes=NIBE_VENTILATION_MIN_REST_DURATION)
        await household_stops()

    for _ in range(
        UPDATE_INTERVAL_MINUTES, NIBE_VENTILATION_MIN_REST_DURATION, UPDATE_INTERVAL_MINUTES
    ):
        await house.cycle(boost=True)
        assert house.taken == ["turn_on"]
    await house.cycle(boost=True)
    assert house.taken == ["turn_on", "turn_on"]


async def test_a_start_the_pump_refused_brings_no_rest(house):
    """The switch reads off meanwhile, as it did before: there was no boost to turn off."""

    async def reads_off():
        house.shows(STATE_UNAVAILABLE)
        house.shows(STATE_OFF)

    house.refuses, house.during_write = True, reads_off
    await house.cycle(boost=True)
    house.refuses = False

    await house.cycle(boost=True)
    assert house.taken == ["turn_on"]


async def test_after_the_households_own_boost_effektguard_need_not_wait(house):
    """Only the end of one of its own starts the rest."""
    await house.cycle(boost=True)
    await house.household_boosts()
    await house.cycle(minutes=NIBE_VENTILATION_MIN_REST_DURATION)
    house.shows(STATE_OFF)
    await house.hass.async_block_till_done()

    await house.cycle(boost=True)
    assert house.taken == ["turn_on", "turn_on"]


async def test_taken_over_while_home_assistant_stops(house):
    """The hot-water boost is ended first, and the household takes the fan over meanwhile."""
    await house.cycle(boost=True)
    house.coordinator._cancel_our_dhw_boost = house.household_boosts

    await house.home_assistant_stops()
    assert house.boosted
    assert house.taken == ["turn_on"]


async def test_a_stop_the_pump_has_taken_is_not_sent_again(house):
    """The switch still shows the boost, and the household may have boosted the fan since."""
    await house.cycle(boost=True)
    house.shows_late = True
    await house.airflow_off()

    await house.airflow_off()
    await house.cycle()
    assert house.taken == ["turn_on", "turn_off"]
