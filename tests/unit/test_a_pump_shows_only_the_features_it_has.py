"""A setting, switch or sensor that cannot work on a pump is not shown for it (features.py).

An IVT reports no minutes of hot water: its setup offered a minimum that did nothing, and its status
called the missing minutes a sensor fault. Its compressor health was always unknown.
"""

from datetime import datetime

import pytest
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry, async_mock_service

from conftest import add_ivt
from custom_components.effektguard.const import (
    CONF_BASE_ROOM_SETPOINT,
    CONF_DHW_MIN_AMOUNT,
    CONF_HEAT_PUMP_MODEL,
    CONF_NIBE_ENTITY,
    DHW_MIN_AMOUNT_DEFAULT,
    DOMAIN,
    MAX_OFFSET,
    MIN_OFFSET,
)

IVT = "ivt_airx_409"
OFFSET = "number.pump_heat_offset_s1_47011"
MINUTES = "sensor.pump_hot_water_amount"
CELSIUS = {"unit_of_measurement": "°C", "device_class": "temperature"}
MINUTES_NOW = 12
MINUTES_STORED = 20
STORED = {CONF_DHW_MIN_AMOUNT: MINUTES_STORED}
NEW_TARGET = 52.0
NIBE = {
    OFFSET: ("0", {"min": MIN_OFFSET, "max": MAX_OFFSET, "step": 1}),
    "sensor.pump_outdoor_temp_bt1_40004": ("-2.0", CELSIUS),
    "sensor.pump_supply_temp_bt25_40071": ("35.0", CELSIUS),
    "sensor.pump_degree_minutes_40940": ("-150", {}),
    "sensor.pump_hot_water_top_bt7_40013": ("43.5", CELSIUS),
    MINUTES: (str(MINUTES_NOW), {"unit_of_measurement": "min"}),
}

COMPRESSOR_HEALTH = "sensor.effektguard_compressor_health_status"
AIRFLOW = {
    "switch.effektguard_airflow_optimization",
    "sensor.effektguard_airflow_enhancement",
    "sensor.effektguard_airflow_thermal_gain",
}


@pytest.fixture
async def set_up(hass, freezer):
    """Set EffektGuard up on a pump, at 04:00: its hot water is due at 07:00."""
    freezer.move_to(datetime(2026, 12, 28, 4, tzinfo=dt_util.get_default_time_zone()))
    async_mock_service(hass, "number", "set_value")
    entries = []

    async def _set_up(model, options=None, without=()):
        data = {CONF_HEAT_PUMP_MODEL: model, CONF_NIBE_ENTITY: OFFSET}
        if model == IVT:
            data |= {CONF_NIBE_ENTITY: add_ivt(hass)["offset"], CONF_BASE_ROOM_SETPOINT: 20.0}
        else:
            for entity_id in NIBE.keys() - set(without):
                hass.states.async_set(entity_id, *NIBE[entity_id])
        entry = MockConfigEntry(domain=DOMAIN, data=data, options=options or {})
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        entries.append(entry)
        return entry

    yield _set_up
    for entry in entries:
        await hass.config_entries.async_unload(entry.entry_id)


async def _settings_page(hass, entry):
    """The settings page: its flow, and the fields in each section with their defaults."""
    form = await hass.config_entries.options.async_init(entry.entry_id)
    return form["flow_id"], {
        str(name): {str(field): field.default() for field in section.schema.schema}
        for name, section in form["data_schema"].schema.items()
    }


def _minutes_in_the_status(hass):
    attributes = hass.states.get("sensor.effektguard_dhw_status").attributes
    assert attributes["within_scheduled_window"]
    return {key: value for key, value in attributes.items() if key.startswith("water_amount")}


@pytest.mark.parametrize(
    ("model", "has_airflow", "is_nibe"),
    [
        ("nibe_f730", True, True),
        ("nibe_f750", True, True),
        ("nibe_f1155", False, True),
        (IVT, False, False),
    ],
)
async def test_a_pump_shows_only_the_features_it_has(hass, set_up, model, has_airflow, is_nibe):
    _, page = await _settings_page(hass, await set_up(model))
    shown = set(hass.states.async_entity_ids())

    assert ("airflow_optimization" in page) == has_airflow
    assert shown & AIRFLOW == (AIRFLOW if has_airflow else set())
    assert (COMPRESSOR_HEALTH in shown) == is_nibe
    assert (CONF_DHW_MIN_AMOUNT in page["domestic_hot_water"]) == is_nibe


@pytest.mark.parametrize("stored", [{}, STORED], ids=["new", "stored earlier"])
async def test_an_ivt_is_saved_without_the_minutes(hass, set_up, stored):
    """What was stored before the setting was hidden stays, and is not shown as a target."""
    entry = await set_up(IVT, stored)
    flow_id, page = await _settings_page(hass, entry)
    assert CONF_DHW_MIN_AMOUNT not in page["domestic_hot_water"]
    page["domestic_hot_water"]["dhw_target_temp"] = NEW_TARGET
    await hass.config_entries.options.async_configure(flow_id, page)
    await hass.async_block_till_done()

    assert entry.options["dhw_target_temp"] == NEW_TARGET
    assert entry.options.get(CONF_DHW_MIN_AMOUNT) == stored.get(CONF_DHW_MIN_AMOUNT)
    assert _minutes_in_the_status(hass) == {}


async def test_a_nibe_compares_its_minutes(hass, set_up):
    await set_up("nibe_f750", STORED)
    status = _minutes_in_the_status(hass)

    assert status["water_amount_current"] == MINUTES_NOW
    assert status["water_amount_target"] == MINUTES_STORED
    assert status["water_amount_status"] == "below_target"


async def test_a_nibe_without_its_sensor_keeps_the_setting_and_says_so(hass, set_up):
    """By brand, not by whether a sensor is found: the sensor may only be turned off."""
    entry = await set_up("nibe_f750", without=[MINUTES])
    _, page = await _settings_page(hass, entry)
    status = _minutes_in_the_status(hass)

    assert page["domestic_hot_water"][CONF_DHW_MIN_AMOUNT] == DHW_MIN_AMOUNT_DEFAULT
    assert status["water_amount_target"] == DHW_MIN_AMOUNT_DEFAULT
    assert status["water_amount_status"] == "sensor_unavailable"
    assert "not available" in status["water_amount_reasoning"]
