"""A sensor says where its reading comes from, or that there is none.

The optional features sensor called degree minutes "estimated" unless a sensor for them was picked by
hand: also when they were read from the sensor that was found, or computed from an IVT's readings. And
the room temperature sensor named the pump's own room sensor as the source of its placeholder.
"""

import pytest
from pytest_homeassistant.common import MockConfigEntry

from conftest import add_ivt
from custom_components.effektguard.const import (
    CONF_ADDITIONAL_INDOOR_SENSORS,
    CONF_BASE_ROOM_SETPOINT,
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_HEAT_PUMP_MODEL,
    CONF_NIBE_ENTITY,
    DOMAIN,
)

OFFSET = "number.f750_heat_offset_s1_47011"
CELSIUS = {"unit_of_measurement": "°C", "device_class": "temperature"}
NIBE = {
    OFFSET: ("0", {"min": -10, "max": 10, "step": 1}),
    "sensor.f750_outdoor_temp_bt1_40004": ("-2.0", CELSIUS),
    "sensor.f750_supply_temp_bt25_40071": ("35.0", CELSIUS),
    "sensor.f750_degree_minutes_40940": ("-150", {}),
}
PICKED = "sensor.picked"
BT50 = "sensor.f750_room_temperature_bt50_40033"


async def set_up(hass, **data):
    """A NIBE's entities, and EffektGuard set up on them: its entry and its coordinator."""
    for entity_id, (state, attributes) in NIBE.items():
        hass.states.async_set(entity_id, state, attributes)
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_NIBE_ENTITY: OFFSET, **data})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry, hass.data[DOMAIN][entry.entry_id]


def _shown(hass):
    features = hass.states.get("sensor.effektguard_optional_features_status").attributes
    return features["degree_minutes"]


async def test_degree_minutes_of_a_nibe_are_read_from_the_sensor_found(hass):
    entry, _ = await set_up(hass)
    assert _shown(hass) == {
        "status": "detected",
        "entity": "sensor.f750_degree_minutes_40940",
        "value": -150.0,
    }
    await hass.config_entries.async_unload(entry.entry_id)


async def test_degree_minutes_of_an_ivt_are_computed_unless_a_sensor_gives_them(hass):
    hass.states.async_set(PICKED, "-90")
    entry, coordinator = await set_up(
        hass,
        **{
            CONF_HEAT_PUMP_MODEL: "ivt_airx_409",
            CONF_NIBE_ENTITY: add_ivt(hass)["offset"],
            CONF_BASE_ROOM_SETPOINT: 20.0,
            CONF_DEGREE_MINUTES_ENTITY: PICKED,
        },
    )
    assert _shown(hass) == {"status": "detected", "entity": PICKED, "value": -90.0}

    hass.states.async_remove(PICKED)
    await coordinator.async_refresh()
    computed = coordinator.data["nibe"].degree_minutes
    assert _shown(hass) == {"status": "computed", "entity": None, "value": computed}
    await hass.config_entries.async_unload(entry.entry_id)


async def test_no_degree_minutes_are_shown_before_the_pump_answers(hass, monkeypatch):
    monkeypatch.delitem(NIBE, "sensor.f750_outdoor_temp_bt1_40004")
    entry, _ = await set_up(hass)
    assert _shown(hass) == {"status": "unavailable", "entity": None, "value": None}
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("extra", [[], ["sensor.gone"]], ids=["none", "one that is gone"])
async def test_a_room_sensor_is_named_only_while_it_reads(hass, extra):
    """21.0 °C is also what a real room reads, so the number does not say which it is."""
    hass.states.async_set(BT50, "21.0", CELSIUS)
    entry, coordinator = await set_up(hass, **{CONF_ADDITIONAL_INDOOR_SENSORS: extra})
    room = hass.states.get("sensor.effektguard_indoor_temperature")
    assert (room.state, room.attributes["nibe_bt50"]) == ("21.0", 21.0)

    hass.states.async_set(BT50, "unavailable", CELSIUS)
    await coordinator.async_refresh()

    room = hass.states.get("sensor.effektguard_indoor_temperature")
    assert (room.state, room.attributes["sensor_count"]) == ("21.0", 0)
    assert "nibe_bt50" not in room.attributes and "placeholder" in room.attributes["note"]
    await hass.config_entries.async_unload(entry.entry_id)
