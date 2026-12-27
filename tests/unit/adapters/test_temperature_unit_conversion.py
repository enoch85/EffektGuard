"""NIBE temperature readings must be normalised to °C (`_read_temperature`).

PumpState documents every temperature as °C and the optimization stack assumes it.
Discovery accepts °F entities, and HA presents a temperature sensor in the user's
preferred unit, so on an imperial install BT1 reading 32 (= 0 °C) and BT25 reading 95
(= 35 °C) would be taken as +32 °C and a 95 °C flow if passed through as bare floats -
driving weather compensation to minimum offset in winter. Conversion must happen after
the unknown-value marker check, so a raw -32768 marker is dropped, not converted.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import State

from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter
from custom_components.effektguard.optimization.dhw_optimizer import IntelligentDHWScheduler

OUTDOOR = "sensor.nibe_bt1_outdoor"
SUPPLY = "sensor.nibe_bt25_supply"
INDOOR = "sensor.nibe_bt50_room"
DEGREE_MINUTES = "sensor.nibe_degree_minutes"
OFFSET = "number.nibe_heat_offset"

CACHE = {
    "outdoor_temp": OUTDOOR,
    "supply_temp": SUPPLY,
    "indoor_temp": INDOOR,
    "degree_minutes": DEGREE_MINUTES,
    "offset": OFFSET,
}


async def _noop() -> None:
    return None


def build_adapter(readings: dict[str, tuple[str, str | None]]) -> NibeAdapter:
    """readings maps entity_id -> (state_value, unit_of_measurement)."""
    hass = MagicMock()

    def get_state(entity_id: str):
        if entity_id not in readings:
            return None
        value, unit = readings[entity_id]
        state = MagicMock()
        state.state = value
        state.attributes = {"unit_of_measurement": unit} if unit else {}
        return state

    hass.states.get.side_effect = get_state

    adapter = NibeAdapter(hass, {"nibe_entity": OFFSET})
    adapter._entity_cache = dict(CACHE)
    adapter.discover_entities = _noop
    return adapter


class TestFahrenheitIsConvertedToCelsius:
    @pytest.mark.asyncio
    async def test_fahrenheit_sensors_are_converted(self):
        """A pump reported entirely in °F must arrive as °C."""
        adapter = build_adapter(
            {
                OUTDOOR: ("32", "°F"),  # 0 °C - freezing
                SUPPLY: ("95", "°F"),  # 35 °C - a normal flow temp
                INDOOR: ("68", "°F"),  # 20 °C
                DEGREE_MINUTES: ("-420", None),
                OFFSET: ("0", None),
            }
        )

        state = await adapter.get_current_state()

        assert state.outdoor_temp == pytest.approx(0.0), (
            f"BT1 at 32 °F is FREEZING, but was read as {state.outdoor_temp:.1f} °C. "
            "Weather compensation would think it is a mild day."
        )
        assert state.supply_temp == pytest.approx(35.0), (
            f"BT25 at 95 °F is a normal 35 °C flow, but was read as "
            f"{state.supply_temp:.1f} °C - an impossible flow temperature."
        )
        assert state.indoor_temp == pytest.approx(20.0)
        assert state.indoor_temp_valid is True

    @pytest.mark.asyncio
    async def test_celsius_sensors_pass_through_unchanged(self):
        """Do not over-correct: °C must not be touched."""
        adapter = build_adapter(
            {
                OUTDOOR: ("-8.4", "°C"),
                SUPPLY: ("38.2", "°C"),
                INDOOR: ("20.6", "°C"),
                DEGREE_MINUTES: ("-420", None),
                OFFSET: ("0", None),
            }
        )

        state = await adapter.get_current_state()

        assert state.outdoor_temp == pytest.approx(-8.4)
        assert state.supply_temp == pytest.approx(38.2)
        assert state.indoor_temp == pytest.approx(20.6)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("unit", [None, "degC", ["°C"]], ids=["none", "unknown", "a list"])
    async def test_missing_unit_is_assumed_celsius(self, unit):
        """Modbus/template sensors often carry no unit. Celsius is the right assumption."""
        adapter = build_adapter(
            {
                OUTDOOR: ("-8.4", unit),
                SUPPLY: ("38.2", unit),
                INDOOR: ("20.6", unit),
                DEGREE_MINUTES: ("-420", None),
                OFFSET: ("0", None),
            }
        )

        state = await adapter.get_current_state()

        assert state.outdoor_temp == pytest.approx(-8.4)
        assert state.supply_temp == pytest.approx(38.2)

    @pytest.mark.asyncio
    async def test_unknown_value_marker_is_still_rejected_before_conversion(self):
        """-32768 is a raw s16 'no reading' marker - it must not be converted, it must be dropped.

        Converting it from °F would yield -18204 °C, a plausible-looking float.
        """
        adapter = build_adapter(
            {
                OUTDOOR: ("-8.4", "°C"),
                SUPPLY: ("38.2", "°C"),
                INDOOR: ("-32768", "°F"),  # disconnected sensor, reported in °F
                DEGREE_MINUTES: ("-420", None),
                OFFSET: ("0", None),
            }
        )

        state = await adapter.get_current_state()

        # The marker must be treated as "no reading", not converted into a temperature.
        assert state.indoor_temp_valid is False
        assert state.indoor_temp > 0  # the placeholder, not -18204


@pytest.mark.parametrize("unit", ["°F", "F"])
@pytest.mark.parametrize(
    "celsius, fahrenheit, kw, starts",
    [
        (("-10", "50"), ("14", "122"), 7.2917, False),
        (("1", "55"), ("33.8", "131"), 6.0, True),
        (("-1.9444444444444444", "51.72222222222222"), ("28.5", "125.1"), 6.0001, False),
    ],
    ids=["above the limit", "at the limit", "just above it"],
)
async def test_the_power_estimate_decides_the_same_in_both_units(
    celsius, fahrenheit, kw, starts, unit
):
    """Without a power reading it decides whether hot water may start: above 6 kW it waits."""
    now = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
    scheduler = IntelligentDHWScheduler()
    scheduler.last_legionella_boost = now - timedelta(days=1)
    for (outdoor, supply), shown in ((celsius, "°C"), (fahrenheit, unit)):
        adapter = build_adapter(
            {
                OUTDOOR: (outdoor, shown),
                SUPPLY: (supply, shown),
                DEGREE_MINUTES: ("-100", None),
                OFFSET: ("0", None),
            }
        )
        pump = await adapter.get_current_state()
        decision = scheduler.should_start_dhw(
            current_dhw_temp=46.0,
            space_heating_demand_kw=pump.power_kw,
            thermal_debt_dm=pump.degree_minutes,
            indoor_temp=21.0,
            target_indoor_temp=21.0,
            outdoor_temp=pump.outdoor_temp,
            price_classification="cheap",
            current_time=now,
        )

        assert pump.power_kw == pytest.approx(kw, abs=1e-4)
        assert decision.should_heat is starts, decision.priority_reason


@pytest.mark.parametrize(
    "hot, unit",
    [
        ("56", "°C"),
        ("56", "C"),
        ("56", None),
        ("56", "degC"),
        ("56", ["°C"]),
        ("132.8", "°F"),
        ("132.8", "F"),
    ],
)
async def test_the_tank_history_is_read_in_celsius(hot, unit, freezer):
    """114.8 °F is 46 °C. As 114.8 °C it was a hygiene cycle, and an overdue one was not made up for."""
    now = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
    freezer.move_to(now)
    tank, cycle, today = "sensor.nibe_bt7_hw_top", now - timedelta(days=9), now - timedelta(hours=1)
    history = [
        State(tank, hot, {"unit_of_measurement": unit} if unit else {}, last_changed=cycle),
        State(tank, "114.8", {"unit_of_measurement": "°F"}, last_changed=today),
    ]
    scheduler = IntelligentDHWScheduler()
    with (
        patch("homeassistant.components.recorder.is_entity_recorded", return_value=True),
        patch("homeassistant.components.recorder.get_instance") as recorder,
    ):
        recorder.return_value.async_add_executor_job = AsyncMock(return_value={tank: history})
        await scheduler.initialize_from_history(MagicMock(), tank)

    assert list(scheduler.bt7_history) == [(cycle, 56.0), (today, 46.0)]
    assert scheduler.last_legionella_boost == cycle
