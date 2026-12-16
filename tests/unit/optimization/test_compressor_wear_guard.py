"""A saturated compressor is asked for no more than its own curve (F-124).

The offset raises the pump's supply setpoint S1. A compressor with no frequency left cannot follow
it: a higher S1 only deepens the degree-minute deficit (DM = integral(BT25 - S1)) and brings the
immersion heater in sooner. Saturation is what the compressor DOES, not a fixed frequency, so the
trigger is fed one five-minute reading after another, as the coordinator feeds it.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.effektguard.adapters.nibe_adapter import NibeState
from custom_components.effektguard.const import (
    COMPRESSOR_HZ_MAX,
    MIN_TEMP_LIMIT,
    PRICE_TOLERANCE_MAX,
    SAFETY_EMERGENCY_OFFSET,
    TOLERANCE_RANGE_MULTIPLIER,
)
from custom_components.effektguard.optimization.decision_engine import DecisionEngine
from custom_components.effektguard.utils.safety_floor import lowest_target_for
from custom_components.effektguard.optimization.effect_layer import EffectManager
from custom_components.effektguard.optimization.prediction_layer import ThermalStatePredictor
from custom_components.effektguard.optimization.price_layer import PriceAnalyzer
from custom_components.effektguard.optimization.thermal_layer import ThermalModel
from custom_components.effektguard.utils.compressor_monitor import CompressorSaturation
from custom_components.effektguard.utils.offset import integer_offset_for

START = datetime(2026, 1, 15, 2, 0, tzinfo=timezone.utc)
CYCLE = timedelta(minutes=5)
TARGET = 21.0
TOLERANCE = 0.5
BAND = TOLERANCE * TOLERANCE_RANGE_MULTIPLIER  # the comfort band the engine hands its layers
CEILING_HZ = 82  # a ceiling the code is never told - it has to find it


def _reading(at: datetime, hz, dm: float, **state) -> NibeState:
    """One five-minute reading."""
    return NibeState(
        outdoor_temp=state.get("outdoor_temp", -12.0),
        indoor_temp=state.get("indoor_temp", TARGET),
        supply_temp=40.0,
        return_temp=35.0,
        degree_minutes=dm,
        current_offset=state.get("current_offset", 0.0),
        is_heating=True,
        is_hot_water=state.get("is_hot_water", False),
        timestamp=at,
        compressor_hz=hz,
        compressor_hz_max=state.get("compressor_hz_max"),
        power_kw=3.0,
        indoor_temp_valid=state.get("indoor_temp_valid", True),
    )


def _feed(readings, airflow=lambda i: False, tracker=None) -> list[bool]:
    """Run one tracker through (Hz, DM, hot water[, the maximum the pump publishes]) readings five
    minutes apart; the verdict after each. A ("clock", minutes) entry moves the clock without a
    reading."""
    tracker, at, verdicts = tracker or CompressorSaturation(), START, []
    for i, entry in enumerate(readings):
        if entry[0] == "clock":
            at += timedelta(minutes=entry[1])
            continue
        hz, dm, hot_water, *top = entry
        reading = _reading(at, hz, dm, compressor_hz_max=top[0] if top else None)
        verdicts.append(tracker.update(reading, hot_water=hot_water, airflow_enhanced=airflow(i)))
        at += CYCLE
    return verdicts


def _climb_to(ceiling: int, cycles: int = 12, dm: float = -300.0) -> list:
    """A compressor answering falling DM: from its minimum up to `ceiling` in an hour."""
    return [
        (min(20 + (ceiling - 20) * i // (cycles - 1), ceiling), dm - 10.0 * i, False)
        for i in range(cycles)
    ]


def _hold(hz: int, cycles: int, dm_from: float, dm_step: float = -10.0) -> list:
    return [(hz, dm_from + dm_step * i, False) for i in range(cycles)]


CLIMBED = _climb_to(CEILING_HZ)  # DM ends at -410
SATURATED = CLIMBED + _hold(CEILING_HZ, 24, -420.0)  # two hours flat out while DM falls
MILD_DAY = [(20 if (i // 6) % 2 else 26, -60.0, False) for i in range(48)]  # 20-26 Hz, DM holding


# Two 45-minute tank charges at 90 Hz, 11 hours apart, DM falling 120/h through each, between space
# heating at 50 Hz - and nothing to say which is which (hot water None).
UNSEEN_CHARGES = [
    (hz, dm, None)
    for hz, dm, _ in _hold(50, 60, -200.0, 0.0)
    + _hold(90, 9, -200.0)
    + _hold(50, 123, -290.0, 0.0)
    + _hold(90, 9, -290.0)
]


class TestTheTrigger:
    """CompressorSaturation: the compressor holds a ceiling it has earned while DM keeps falling."""

    def test_a_compressor_holding_its_ceiling_while_dm_falls_is_saturated(self):
        assert _feed(SATURATED)[-1] is True

    @pytest.mark.parametrize(
        "after",
        [
            pytest.param(_hold(CEILING_HZ, 6, -660.0, +10.0), id="dm-recovering-at-the-ceiling"),
            pytest.param(
                [(100, -660.0, True)] * 3 + _hold(CEILING_HZ, 3, -700.0),
                id="a-short-hot-water-run-above-the-ceiling",
            ),
            pytest.param(
                [(CEILING_HZ, -660.0, None)] * 3 + _hold(CEILING_HZ, 3, -700.0),
                id="a-short-spell-blind-to-hot-water",
            ),
            pytest.param(
                [(CEILING_HZ - 15, -660.0, False)] + _hold(CEILING_HZ, 2, -670.0),
                id="one-stray-reading",
            ),
            pytest.param(
                [(CEILING_HZ + 15, -660.0, False)] + _hold(CEILING_HZ, 2, -670.0),
                id="one-stray-reading-above",
            ),
            pytest.param(_hold(CEILING_HZ, 12 * 30, -660.0), id="thirty-hours-flat-out"),
            pytest.param(
                [(100, -660.0, True)] * 7 + _hold(CEILING_HZ, 4, -700.0),
                id="a-hot-water-run-longer-than-a-window",
            ),
            pytest.param(
                [(100, -660.0, True)] * 7
                + [(CEILING_HZ - 20, -700.0, False)]
                + _hold(CEILING_HZ, 3, -710.0),
                id="ramping-back-after-hot-water",
            ),
        ],
    )
    def test_it_stays_saturated_while_the_compressor_stays_at_its_ceiling(self, after):
        assert all(_feed(SATURATED + after)[len(SATURATED) :])

    @pytest.mark.parametrize(
        "after",
        [
            pytest.param(_hold(CEILING_HZ + 12, 6, -660.0), id="a-climb"),
            pytest.param(
                [(CEILING_HZ + i // 3, -660.0 - 10.0 * i, False) for i in range(18)],
                id="a-climb-too-slow-to-leave-the-band",
            ),
            pytest.param(_hold(CEILING_HZ - 12, 6, -660.0), id="a-back-off"),
            pytest.param(
                _hold(CEILING_HZ, 12 * 24, -660.0, 0.0)
                + [(0, -660.0, False)]
                + _hold(CEILING_HZ, 24, -660.0),
                id="a-new-run-at-the-ceiling-a-day-later",
            ),
            pytest.param([(0, -660.0, False)], id="a-stop"),
            pytest.param([(None, -660.0, False)], id="a-dropout"),
            pytest.param([(0, -660.0, True)], id="a-stop-while-hot-water-is-asked-for"),
            pytest.param([(1, -660.0, False)], id="a-stop-the-pump-reports-as-1-hz"),
            pytest.param(
                [(100, -660.0, True), ("clock", 20), (CEILING_HZ, -670.0, False)],
                id="a-gap-after-hot-water",
            ),
            pytest.param(
                [(100, -660.0, True)] * 7 + _hold(CEILING_HZ - 12, 4, -700.0),
                id="headroom-after-a-long-hot-water-run",
            ),
            pytest.param([("clock", 20), (CEILING_HZ, -670.0, False)], id="a-gap-in-readings"),
            pytest.param([("clock", -60), (CEILING_HZ, -670.0, False)], id="the-clock-going-back"),
        ],
    )
    def test_it_lets_go_when_the_compressor_shows_headroom_or_the_run_ends(self, after):
        assert _feed(SATURATED + after)[-1] is False

    @pytest.mark.parametrize(
        "readings",
        [
            pytest.param(_hold(20, 36, -260.0), id="start-up-hold-at-the-minimum"),
            pytest.param(
                MILD_DAY + [(0, -60.0, False)] * 2 + _hold(22, 8, -60.0, -14.0),
                id="start-up-hold-after-a-mild-day",
            ),
            pytest.param(_hold(55, 36, -260.0), id="a-frozen-reading"),
            pytest.param(
                CLIMBED
                + [
                    (CEILING_HZ - 15 if i % 6 == 5 else CEILING_HZ, -420.0 - 10.0 * i, False)
                    for i in range(24)
                ],
                id="a-reading-off-the-ceiling-in-every-window",
            ),
            pytest.param(
                CLIMBED
                + _hold(CEILING_HZ, 12, -410.0, 0.0)
                + [(100, -410.0, True)] * 3
                + _hold(CEILING_HZ, 2, -440.0, -30.0),
                id="dm-falling-over-too-few-readings",
            ),
            pytest.param(_hold(CEILING_HZ, 36, -260.0), id="a-run-that-began-at-the-ceiling"),
            pytest.param(
                CLIMBED + _hold(CEILING_HZ, 24, -420.0, 0.0), id="flat-out-but-holding-its-dm"
            ),
            pytest.param(
                CLIMBED
                + [
                    (100 if i % 6 == 5 else CEILING_HZ, -420.0 - 40.0 * (i // 6), i % 6 == 5)
                    for i in range(24)
                ],
                id="dm-falling-only-for-hot-water",
            ),
            pytest.param(UNSEEN_CHARGES, id="hot-water-it-cannot-see"),
        ],
    )
    def test_without_that_evidence_it_is_not_saturated(self, readings):
        assert not any(_feed(readings))

    def test_a_compressor_climbing_past_its_old_highs_is_not_saturated(self):
        """At the old high it may look stuck for a while; climbing on, it plainly is not."""
        readings = (
            _climb_to(60)
            + _hold(60, 24, -400.0, 0.0)
            + [(60 + i // 2, -400.0 - 10.0 * i, False) for i in range(36)]
        )

        assert _feed(readings)[-1] is False

    def test_a_ramp_out_of_hot_water_is_no_ceiling(self):
        """Ramping down from a charge above the ceiling, the compressor passes levels it never held
        flat: none of them may become the ceiling the saturation after it is judged against."""
        readings = (
            SATURATED
            + [(100, -660.0, True)] * 7
            + [(110, -700.0, False), (100, -705.0, False)]
            + _hold(CEILING_HZ, 12, -710.0)
        )

        assert _feed(readings)[-1] is True

    def test_back_at_its_ceiling_after_backing_off_it_is_saturated_again(self):
        """Not climbing: the reference is the highest level an hour or more old, not the newest."""
        readings = (
            SATURATED + _hold(CEILING_HZ - 12, 8, -660.0, +5.0) + _hold(CEILING_HZ, 9, -620.0)
        )

        assert _feed(readings)[-1] is True

    def test_diagnostics_show_no_level_once_the_compressor_stops(self):
        tracker = CompressorSaturation()

        _feed(SATURATED + [(0, -660.0, False)], tracker=tracker)

        assert (tracker.level, tracker.ceiling) == (None, None)

    def test_a_ceiling_ages_out_of_the_memory(self):
        """Yesterday's higher ceiling must not hide today's: after a day it no longer counts."""
        day = 12 * 24
        readings = (
            _climb_to(95)
            + _hold(95, 12, -400.0)
            + [(20 if i % 24 < 6 else 50, -300.0, False) for i in range(day)]
            + SATURATED
        )

        assert _feed(readings)[-1] is True

    def test_enhanced_airflow_keeps_its_own_ceiling(self):
        """An exhaust-air pump tops out higher with enhanced ventilation; neither ceiling may
        hide the other, or the guard is blind for a day after every boost."""
        enhanced = range(len(SATURATED), len(SATURATED) + 36)
        readings = (
            SATURATED
            + _climb_to(110, dm=-660.0)
            + _hold(110, 24, -780.0)
            + _hold(CEILING_HZ, 18, -1020.0)
        )

        verdicts = _feed(readings, airflow=lambda i: i in enhanced)

        assert verdicts[len(SATURATED) + 35] is True, "saturated at the enhanced ceiling"
        assert verdicts[-1] is True, "saturated again at the normal ceiling after the boost"

    @pytest.mark.parametrize("dm_step, saturated", [(0.0, True), (+10.0, False)])
    def test_at_the_inverters_maximum_it_needs_no_falling_dm(self, dm_step, saturated):
        """At COMPRESSOR_HZ_MAX there is no frequency left whatever the memory holds - unless the
        compressor is gaining on its degree minutes."""
        assert _feed(_hold(COMPRESSOR_HZ_MAX - 3, 7, -300.0, dm_step))[-1] is saturated


def _published(readings, top: int) -> list:
    """The same readings, each with the maximum the pump published alongside it."""
    return [(hz, dm, hot_water, top) for hz, dm, hot_water in readings]


class TestThePumpsOwnMaximum:
    """Where the pump publishes its current maximum frequency, that is the ceiling: none to learn.

    The owner's F750 moves it. On 2026-10-13 it allowed 120 Hz until 03:15, then 92, 83, 91 and 86
    over the next two hours, its compressor at each while degree minutes fell from -626 to -940.
    """

    def test_at_its_published_maximum_it_is_saturated_though_it_ran_higher_today(self):
        """F-124: a level held earlier in the day hid the saturation at a lower one."""
        readings = _published(_climb_to(98) + _hold(98, 12, -410.0, 0.0), COMPRESSOR_HZ_MAX)
        readings += _published(_hold(86, 12, -410.0), 86)

        assert _feed(readings)[-1] is True

    def test_below_its_published_maximum_it_has_frequency_to_give(self):
        """The highest level it has held is not its limit when the pump says it may go higher."""
        assert not any(_feed(_published(SATURATED, COMPRESSOR_HZ_MAX)))

    @pytest.mark.parametrize("dm_step, saturated", [(-10.0, True), (0.0, False)])
    def test_at_its_published_maximum_degree_minutes_must_fall(self, dm_step, saturated):
        """Flat out and holding its degree minutes, a compressor is keeping up: 8 of the 10 long
        stretches the owner's F750 spent at its maximum in October 2026 were like that."""
        assert _feed(_published(_hold(86, 12, -410.0, dm_step), 86))[-1] is saturated

    @pytest.mark.parametrize(
        "after",
        [
            pytest.param([(86, -780.0, False)] + _published(_hold(86, 11, -790.0), 86), id="one"),
            pytest.param(_hold(86, 48, -780.0), id="from-then-on"),
        ],
    )
    def test_a_reading_without_its_maximum_is_judged_on_a_ceiling_learned_all_along(self, after):
        """The learned ceiling keeps learning while the pump publishes its maximum, so readings that
        come without one are judged with the history behind them, not on an empty memory."""
        readings = _published(_climb_to(86) + _hold(86, 36, -420.0), 86)

        assert all(_feed(readings + after)[len(readings) - 1 :])

    def test_a_stray_reading_off_its_maximum_does_not_release_it(self):
        """Held while the frequency stays at its maximum, as a learned ceiling is held."""
        readings = _published(_hold(86, 12, -410.0), 86)
        readings += [(71, -530.0, False, 86)] + _published(_hold(86, 2, -540.0), 86)

        verdicts = _feed(readings)

        assert verdicts[11] and all(verdicts[12:])


ASKED = 3.0  # a raise the layers ask for, for the guards that follow them


def _engine(
    target: float = TARGET, tolerance: float = TOLERANCE, predictor=None, asks: float | None = None
) -> DecisionEngine:
    """An engine whose layers ask for `asks` when it is given, else what the real layers ask for.

    The degree-minute ladder raises only for a room below its floor, and these tests place a
    room across its whole comfort band: what follows the layers is what they are about. No model
    profile, so the immersion guard - which reads the profile's immersion start - stays out of them;
    it has tests of its own.
    """
    engine = DecisionEngine(
        price_analyzer=PriceAnalyzer(),
        effect_manager=EffectManager(MagicMock()),
        thermal_model=ThermalModel(0.7, 1.0),
        config={
            "target_indoor_temp": target,
            "tolerance": tolerance,
            "optimization_mode": "balanced",
            "latitude": 59.33,
            "heating_type": "radiator",
            "heat_loss_coefficient": 150.0,
            "thermal_mass": 0.7,
            "insulation_quality": 1.0,
        },
        thermal_predictor=predictor,
    )
    if asks is not None:
        engine._aggregate_layers = lambda layers, starvation=0.0: asks
    return engine


def _decision(saturated: bool, dm: float = -600.0, engine=None, **state):
    return (engine or _engine()).calculate_decision(
        nibe_state=_reading(START, CEILING_HZ, dm, **state),
        price_data=None,
        weather_data=None,
        current_peak=0.0,
        current_power=3.0,
        compressor_saturated=saturated,
    )


def _offset(saturated: bool, dm: float = -600.0, engine=None, **state) -> float:
    return _decision(saturated, dm, engine, **state).offset


class TestTheCap:
    """Saturated, the engine asks for the pump's own curve - unless the room needs the heat."""

    @pytest.mark.parametrize("above", [0.0, 0.1])
    @pytest.mark.parametrize("current_offset", [0.0, 3.0])
    def test_a_saturated_compressor_gets_its_own_curve(self, current_offset, above):
        """At the top of its comfort band or above a raise is declined, and one already on the
        register is withdrawn - never turned into a cut."""
        top = {
            "indoor_temp": TARGET + BAND + above,
            "current_offset": current_offset,
            "engine": _engine(asks=ASKED),
        }

        assert _offset(False, **top) > 0.5, "precondition: a raise"
        assert _offset(True, **top) == 0.0

    @pytest.mark.parametrize(
        "saturated, indoor, capped",
        [
            pytest.param(False, TARGET + BAND, False, id="not-saturated"),
            pytest.param(True, TARGET + BAND, True, id="a-raise-withdrawn"),
            pytest.param(True, TARGET + 1.5, False, id="a-cut-standing"),
        ],
    )
    def test_the_decision_says_when_it_withdrew_a_raise(self, saturated, indoor, capped):
        """The coordinator's volatility gate lets the withdrawal through on this, and only that:
        every other reversal it still holds for its 45 minutes."""
        assert _decision(saturated, indoor_temp=indoor).saturation_capped is capped

    @pytest.mark.parametrize("share", [0.25, 0.5, 1.0, 1.5])
    def test_lower_in_the_band_a_share_of_the_raise_passes(self, share):
        """Half at the target, all of it at the band's lower edge: there, immersion heat is the heat
        the house is short of."""
        room = {"indoor_temp": TARGET + BAND - share * 2 * BAND, "engine": _engine(asks=ASKED)}
        asked = _offset(False, **room)

        assert asked > 0.5, "precondition: a raise"
        assert _offset(True, **room) == pytest.approx(asked * min(share, 1.0))

    def test_at_the_bands_lower_edge_nothing_is_capped(self):
        """Read in tenths, as a sensor reports it: 21.0 + 0.2 - 20.8 falls a hair short of 0.4 in
        floating point, and must not pass for a cap."""
        edge = round(TARGET - BAND, 1)

        assert _offset(True, indoor_temp=edge) == _offset(False, indoor_temp=edge)

    def test_a_cut_stands(self):
        cut = _offset(False, indoor_temp=TARGET + 1.5)

        assert cut < 0.0, "precondition: a cut"
        assert _offset(True, indoor_temp=TARGET + 1.5) == cut

    def test_past_the_immersion_limit_it_is_neither_cut_nor_raised(self):
        top = {"dm": -1600.0, "indoor_temp": TARGET + BAND, "engine": _engine(asks=ASKED)}

        assert _offset(False, **top) > 0.5, "precondition: a raise"
        assert _offset(True, **top) == 0.0

    def test_without_a_room_sensor_nothing_says_the_house_is_short(self):
        assert _offset(False, indoor_temp_valid=False) > 0.5, "precondition: a raise"
        assert _offset(True, indoor_temp_valid=False) == 0.0

    def test_the_absolute_safety_floor_still_wins(self):
        """With the lowest target and the widest slider the band's edge sits under MIN_TEMP_LIMIT,
        so the comfort share alone would let only part of the safety offset through."""
        engine = _engine(target=lowest_target_for(MIN_TEMP_LIMIT), tolerance=PRICE_TOLERANCE_MAX)

        offset = _offset(True, engine=engine, indoor_temp=MIN_TEMP_LIMIT - 0.1)

        assert offset == SAFETY_EMERGENCY_OFFSET

    @staticmethod
    def _room_at_the_band_top(monkeypatch, drop: float) -> dict:
        """A room that fell `drop` C over the last two hours to the top of its band (a negative
        drop rose); its predictor's two-hour slope is -drop / 2 C/h."""
        monkeypatch.setattr(dt_util, "now", lambda time_zone=None: START)
        monkeypatch.setattr(dt_util, "utcnow", lambda: START)
        top = TARGET + BAND
        predictor = ThermalStatePredictor()
        for k in range(25):
            predictor.record_state(
                timestamp=START - CYCLE * (24 - k),
                indoor_temp=top + drop - drop * k / 24,
                outdoor_temp=-12.0,
                heating_offset=0.0,
                flow_temp=40.0,
                degree_minutes=-600.0,
            )
        return {"engine": _engine(predictor=predictor, asks=ASKED), "indoor_temp": top}

    def test_a_room_two_ticks_down_in_two_hours_gets_the_whole_raise(self, monkeypatch):
        """On a slab the room falls for hours after the guard holds back: what it holds back from a
        cooling room is the reserve the house lacks by the time it reaches the band's lower edge."""
        room = self._room_at_the_band_top(monkeypatch, drop=0.2)  # -0.1 C/h
        asked = _offset(False, **room)

        assert asked > 0.5, "precondition: a raise"
        assert _offset(True, **room) == asked

    def test_a_steady_room_read_to_a_tenth_of_a_degree_gets_one_answer(self, monkeypatch):
        """BT50 reports to 0.1 C, so a steady room's two-hour slope flips between -0.05, 0 and
        +0.05 C/h on one tick. A sign test passed the whole raise at -0.05 and withdrew it at 0 or
        above: the register moved three degrees every five minutes while the compressor was
        saturated (control review F-1: 36 writes in 36 cycles)."""
        offsets = {
            drop: _offset(True, **self._room_at_the_band_top(monkeypatch, drop))
            for drop in (0.1, 0.0, -0.1)
        }

        assert max(offsets.values()) - min(offsets.values()) == pytest.approx(0.0), offsets

    def test_the_raise_grows_with_the_rate_the_room_falls(self, monkeypatch):
        passed = [
            _offset(True, **self._room_at_the_band_top(monkeypatch, drop))
            for drop in (0.1, 0.125, 0.15, 0.175, 0.2)
        ]

        assert passed == sorted(passed) and passed[0] < passed[-1], passed

    def test_a_damped_safety_offset_is_left_alone(self, monkeypatch):
        """A house below MIN_TEMP_LIMIT that is warming fast gets a damped safety offset. Nothing
        here may take it lower - the cap only ever trims a raise above the safety floor."""
        monkeypatch.setattr(dt_util, "now", lambda time_zone=None: START)
        monkeypatch.setattr(dt_util, "utcnow", lambda: START)
        predictor = ThermalStatePredictor()
        for k in range(12):  # 16.0 -> 17.9 C in the last hour
            predictor.record_state(
                timestamp=START - CYCLE * (12 - k),
                indoor_temp=16.0 + 0.17 * k,
                outdoor_temp=-10.0,
                heating_offset=10.0,
                flow_temp=45.0,
                degree_minutes=-300.0,
            )
        engine = _engine(predictor=predictor)
        cold = {"engine": engine, "indoor_temp": MIN_TEMP_LIMIT - 0.1, "dm": -300.0}
        damped = _offset(False, **cold)

        assert 0.0 < damped < SAFETY_EMERGENCY_OFFSET, "precondition: a damped safety offset"
        assert _offset(True, **cold) == damped


def _share_of_the_raise(share: float, **state) -> dict:
    """A room placed so that the guard lets `share` of the raise through (no cooling trend)."""
    return {"indoor_temp": TARGET + BAND - share * 2 * BAND, "engine": _engine(asks=ASKED), **state}


def _asked(state: dict) -> float:
    """The engine's raise before the guard: not saturated, and no maximum to be at."""
    return _offset(False, **{**state, "compressor_hz_max": None})


class TestTheRegister:
    """The register holds whole degrees and moves only once the ask is a whole degree away from it:
    the cap has to land on it, or it stays on the pump as degree-minute debt (F-124)."""

    def test_saturated_a_withdrawal_under_one_degree_reaches_the_register(self):
        """The guard allows +0.3 and the register holds +1: without this rule it kept +1."""
        room = _share_of_the_raise(0.1, current_offset=1.0, compressor_hz_max=CEILING_HZ)
        allowed = _asked(room) * 0.1

        assert 0.0 < allowed < 0.5, "precondition: a share under half a degree"
        assert integer_offset_for(allowed, 1) == 1, "precondition: the register would keep +1"
        assert _offset(True, **room) == 0.0
        assert integer_offset_for(_offset(True, **room), 1) == 0

    def test_saturated_the_nearest_whole_degree_keeps_the_rooms_share(self):
        room = _share_of_the_raise(0.3, current_offset=1.0, compressor_hz_max=CEILING_HZ)
        allowed = _asked(room) * 0.3

        assert 0.5 <= allowed < 1.0, "precondition: nearest to the +1 the register holds"
        assert _offset(True, **room) == pytest.approx(allowed)

    def test_saturated_a_register_already_lower_is_left_alone(self):
        room = _share_of_the_raise(0.1, current_offset=0.0, compressor_hz_max=CEILING_HZ)

        assert _offset(True, **room) == pytest.approx(_asked(room) * 0.1)

    def test_without_a_published_maximum_the_register_keeps_its_whole_degree(self):
        """A learned ceiling moves with our own cut (an F2040 behind its SMO): the old rule stands."""
        room = _share_of_the_raise(0.1, current_offset=1.0)

        assert _offset(True, **room) == pytest.approx(_offset(False, **room) * 0.1)

    @pytest.mark.parametrize("below_max", [0, 3], ids=["at-it", "within-the-band"])
    def test_at_its_published_maximum_a_raise_gets_only_the_rooms_share(self, below_max):
        """DM still holds, so the verdict says not saturated - yet there is no frequency left."""
        top = {
            "indoor_temp": TARGET + BAND,
            "current_offset": 1.0,
            "compressor_hz_max": CEILING_HZ + below_max,
            "engine": _engine(asks=ASKED),
        }

        assert _offset(False, **{**top, "compressor_hz_max": None}) > 1.5, "precondition: a raise"
        decision = _decision(False, **top)
        assert decision.offset == 1.0
        assert "Compressor at max" in decision.reasoning

    def test_at_its_published_maximum_nothing_on_the_register_is_withdrawn(self):
        top = {"indoor_temp": TARGET + BAND, "current_offset": 5.0, "compressor_hz_max": CEILING_HZ}
        asked = _offset(False, **{**top, "compressor_hz_max": None})

        assert asked < 5.0, "precondition: the engine asks below the register"
        assert _offset(False, **top) == pytest.approx(asked)

    def test_at_its_published_maximum_a_room_low_in_its_band_gets_the_raise(self):
        low = {"indoor_temp": TARGET - BAND, "current_offset": 0.0, "compressor_hz_max": CEILING_HZ}

        assert _offset(False, **low) == pytest.approx(
            _offset(False, **{**low, "compressor_hz_max": None})
        )

    @pytest.mark.parametrize(
        "state",
        [
            pytest.param({"compressor_hz_max": CEILING_HZ + 10}, id="frequency-left"),
            pytest.param({"compressor_hz_max": None}, id="no-published-maximum"),
            pytest.param({"compressor_hz_max": CEILING_HZ, "is_hot_water": True}, id="hot-water"),
        ],
    )
    def test_otherwise_the_raise_passes(self, state):
        top = {"indoor_temp": TARGET + BAND, "current_offset": 1.0, "engine": _engine(asks=ASKED)}

        assert _offset(False, **top, **state) == pytest.approx(
            _offset(False, **top, compressor_hz_max=None)
        )
