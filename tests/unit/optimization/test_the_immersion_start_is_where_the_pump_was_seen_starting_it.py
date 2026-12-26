"""The immersion guard keeps off the immersion start the pump has shown, not its model's.

A NIBE pump starts its immersion heater where its degree minutes cross its own setting, and an
installer can move that far from the model profile's factory value: the owner's F750 starts at
-1450, its profile says -700. The pump publishes the immersion heater's power. Read while the
compressor heats the house, a reading with the immersion heater off followed by one with it on puts
the start at the second reading's degree minutes; two with it off put it deeper than both. Hot water
runs the same immersion heater at any degree minutes, so it teaches nothing, and nothing moves the
start shallower than the factory value.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.base import PumpState
from custom_components.effektguard.const import (
    DM_RATE_WINDOW_MINUTES,
    DOMAIN,
    IMMERSION_GUARD_ENGAGE_DM,
    IMMERSION_GUARD_PAUSE_HOURS,
    IMMERSION_START_MAX_GAP_MINUTES,
    IMMERSION_START_MEMORY,
    MODE_CONFIGS,
    OPTIMIZATION_MODE_BALANCED,
    UPDATE_INTERVAL_MINUTES,
)
from custom_components.effektguard.models.ivt.airx_409 import IvtAirX409Profile
from custom_components.effektguard.models.nibe import NibeF750Profile
from custom_components.effektguard.optimization.decision_engine import DecisionEngine
from custom_components.effektguard.optimization.effect_layer import EffectManager
from custom_components.effektguard.optimization.price_layer import PriceAnalyzer
from custom_components.effektguard.optimization.thermal_layer import ThermalModel

START = datetime(2026, 1, 15, 2, 0, tzinfo=timezone.utc)
CYCLE = timedelta(minutes=UPDATE_INTERVAL_MINUTES)
TARGET = 21.0
ROOM = TARGET - MODE_CONFIGS[OPTIMIZATION_MODE_BALANCED].room_floor_below_target + 0.4
ASKED = 2.0  # what the layers ask for: the guard caps it or lets it stand
FACTORY = NibeF750Profile().immersion_start_dm
OWN_START = -1450.0  # the owner's F750: start compressor -250, start diff additional heat 1200
IMMERSION_KW = 0.5  # the owner's F750's first immersion heater step
DEEPER_THAN_FACTORY = FACTORY - 300.0
# An immersion heater that may not start (NIBE's "stop additional heat") stays off this deep
BLOCKED = -2000.0


def _fall(start: float) -> list[float]:
    """Degree minutes falling 600 an hour from `start`, five readings."""
    return [start - 50.0 * i for i in range(5)]


# Past where the guard engages for the factory start, short of where it engages for the owner's
PAST_FACTORY = _fall(FACTORY + 300.0)
NEAR_OWN = _fall(OWN_START + IMMERSION_GUARD_ENGAGE_DM)
# 300 DM an hour, all of it short of where the guard engages for the factory start
SHALLOW = [FACTORY + IMMERSION_GUARD_ENGAGE_DM + 150.0 - 25.0 * i for i in range(5)]


# A pause of the measured AirX 409 on 26 December 2026, five minutes apart: its compressor starts at
# -235, and degree minutes turn when the heat comes.
IVT_PAUSE = [-124.0, -158.0, -194.0, -236.0, -257.0]


class _Pump:
    """An engine fed readings five minutes apart, the layers' ask fixed."""

    def __init__(self, profile=NibeF750Profile):
        self.ask = ASKED
        self.engine = DecisionEngine(
            price_analyzer=PriceAnalyzer(),
            effect_manager=EffectManager(MagicMock()),
            thermal_model=ThermalModel(0.7),
            config={
                "target_indoor_temp": TARGET,
                "tolerance": 0.5,
                "optimization_mode": OPTIMIZATION_MODE_BALANCED,
                "latitude": 59.33,
                "heating_type": "radiator",
            },
            heat_pump_model=profile(),
        )
        self.engine._aggregate_layers = lambda layers, starvation=0.0: self.ask
        self.now = START

    def read(self, degree_minutes, immersion_kw=0.0, *, step=CYCLE, **state):
        decision = self.engine.calculate_decision(
            nibe_state=PumpState(
                outdoor_temp=-5.0,
                indoor_temp=ROOM,
                supply_temp=35.0,
                return_temp=30.0,
                degree_minutes=degree_minutes,
                current_offset=0.0,
                is_heating=state.get("is_heating", True),
                is_hot_water=state.get("is_hot_water", False),
                timestamp=self.now,
                immersion_power_kw=immersion_kw,
            ),
            price_data=None,
            weather_data=None,
            current_peak=0.0,
            current_power=3.0,
        )
        self.now += step
        return decision

    def immersion_switches_on(self, at_dm, immersion_kw=IMMERSION_KW, **state):
        """Immersion heater off just short of `at_dm`, then on at `at_dm`: one reading each."""
        self.read(at_dm + 10.0, 0.0, **state)
        self.read(at_dm, immersion_kw, **state)

    def falls(self, readings=PAST_FACTORY) -> bool:
        """Whether the guard caps a 600 DM/h fall, the immersion heater off on its last reading."""
        self.now += timedelta(minutes=DM_RATE_WINDOW_MINUTES) * 2  # the guard's readings forgotten
        return [self.read(dm) for dm in readings][-1].immersion_capped


@pytest.mark.parametrize(
    ("readings", "shown"),
    [
        pytest.param([(OWN_START, 0.0)], False, id="nothing-shown"),
        pytest.param([(OWN_START + 10.0, 0.0), (OWN_START, IMMERSION_KW)], True, id="a-start"),
        pytest.param([(OWN_START + 10.0, 0.0), (OWN_START, 0.0)], True, id="held-off"),
    ],
)
def test_what_the_pump_shows_past_the_factory_value_moves_the_guard_there(readings, shown):
    """Shown its immersion heater starting at -1450, or staying off there, the pump may fall past
    the factory -700 for the room's heat, and the guard holds it off -1450 instead."""
    pump = _Pump()
    for degree_minutes, immersion_kw in readings:
        pump.read(degree_minutes, immersion_kw)

    assert pump.falls() is not shown
    assert pump.falls(NEAR_OWN)


@pytest.mark.parametrize(
    ("fall", "cut"),
    [
        pytest.param(IVT_PAUSE, False, id="an-ordinary-pause"),
        pytest.param([*IVT_PAUSE, -305.0], True, id="deeper-than-any-pause"),
        pytest.param([-85.0 * i for i in range(4)], True, id="too-fast-to-answer"),
    ],
)
def test_the_guard_lets_an_ordinary_pause_be_on_a_pump_that_starts_deep(fall, cut):
    """Within IMMERSION_GUARD_ENGAGE_DM of its immersion start the AirX 409 is only pausing."""
    pump = _Pump(IvtAirX409Profile)

    assert (min(pump.read(dm).offset for dm in fall) < 0.0) is cut


def test_the_guard_answers_a_changed_offset_within_the_time_it_counts_on():
    """One reading a millisecond late, and the next three fall short of the span."""
    pump, late = _Pump(IvtAirX409Profile), timedelta(milliseconds=1)
    written = pump.now
    pump.now += CYCLE + late
    pump.read(0.0, step=CYCLE - late)

    answered = next(
        pump.now - CYCLE for dm in (-85.0, -170.0, -255.0, -340.0) if pump.read(dm).offset < 0.0
    )

    assert answered - written <= timedelta(hours=IMMERSION_GUARD_PAUSE_HOURS)


@pytest.mark.parametrize(
    "state",
    [
        pytest.param({"is_hot_water": True}, id="hot-water"),
        pytest.param({"is_hot_water": None}, id="priority-unknown"),
        pytest.param({"is_heating": False}, id="compressor-not-heating"),
    ],
)
def test_an_immersion_heater_run_for_anything_but_space_heating_teaches_nothing(state):
    pump = _Pump()
    pump.immersion_switches_on(OWN_START, **state)

    assert pump.falls()


@pytest.mark.parametrize(
    ("before", "step"),
    [
        pytest.param(
            0.0, timedelta(minutes=IMMERSION_START_MAX_GAP_MINUTES) + CYCLE, id="too-far-apart"
        ),
        pytest.param(IMMERSION_KW, CYCLE, id="already-running"),
    ],
)
def test_readings_that_do_not_show_the_immersion_heater_switch_on_teach_nothing(before, step):
    pump = _Pump()
    pump.read(OWN_START + 10.0, before, step=step)
    pump.read(OWN_START, IMMERSION_KW)

    assert pump.falls()


def test_one_reading_deep_with_the_immersion_heater_off_is_not_a_depth_held():
    """A single reading far past the start between two shallow ones - a glitch, or a reset."""
    pump = _Pump()
    for degree_minutes in (FACTORY + 300.0, BLOCKED, FACTORY + 300.0):
        pump.read(degree_minutes)

    assert pump.falls(NEAR_OWN)


def test_a_start_outweighs_the_depth_held_with_the_immersion_heater_off():
    """An immersion heater that may not start stays off far past its start; once it switches on,
    where it does is the start."""
    pump = _Pump()
    pump.read(BLOCKED + 10.0)
    pump.read(BLOCKED)
    assert not pump.falls(NEAR_OWN)

    pump.immersion_switches_on(OWN_START)
    assert pump.falls(NEAR_OWN)


@pytest.mark.parametrize(
    "immersion_kw",
    [pytest.param(IMMERSION_KW, id="a-start"), pytest.param(0.0, id="held-off")],
)
def test_nothing_shallower_than_the_factory_value_moves_the_start(immersion_kw):
    """The immersion heater is off at shallow degree minutes nearly all the time, and one switched
    on there for anything else says nothing of its start: the factory value stays the shallowest."""
    pump = _Pump()
    pump.read(SHALLOW[0] - 10.0)
    pump.read(SHALLOW[0] - 20.0, immersion_kw)

    assert not pump.falls(SHALLOW)


def test_the_start_is_the_shallowest_of_the_last_starts_seen():
    """A start seen shallower is followed at once; one deeper, once the shallower ones are gone."""
    pump = _Pump()
    pump.immersion_switches_on(DEEPER_THAN_FACTORY)
    for _ in range(IMMERSION_START_MEMORY - 1):
        pump.immersion_switches_on(OWN_START)
    assert pump.falls()

    pump.immersion_switches_on(OWN_START)
    assert not pump.falls()

    pump.immersion_switches_on(DEEPER_THAN_FACTORY)
    assert pump.falls()


@pytest.mark.parametrize(
    ("shown", "in_force"),
    [
        pytest.param({"starts": [[START.isoformat(), OWN_START]]}, OWN_START, id="a-start"),
        pytest.param({"held_off": BLOCKED}, BLOCKED, id="held-off"),
    ],
)
async def test_the_coordinator_stores_it_across_a_restart(hass, hass_storage, shown, in_force):
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={})
    entry.add_to_hass(hass)
    before = await _create_coordinator(hass, entry)
    before.engine.immersion_start.restore(shown)
    await before._save_learned_data(
        before.adaptive_learning, before.thermal_predictor, before.weather_learner
    )

    after = await _create_coordinator(hass, entry)  # restart

    assert after.engine.immersion_start_in_force() == in_force


async def test_a_start_saved_before_the_rename_is_read_back(hass, hass_storage):
    """v0.9.0 saved it as "heater_start": an upgrade must not forget what the pump has shown."""
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={})
    entry.add_to_hass(hass)
    before = await _create_coordinator(hass, entry)
    before.engine.immersion_start.restore({"starts": [[START.isoformat(), OWN_START]]})
    await before._save_learned_data(
        before.adaptive_learning, before.thermal_predictor, before.weather_learner
    )
    saved = next(s["data"] for s in hass_storage.values() if "immersion_start" in s.get("data", {}))
    saved["heater_start"] = saved.pop("immersion_start")

    after = await _create_coordinator(hass, entry)  # restart on the renamed code

    assert after.engine.immersion_start_in_force() == OWN_START
