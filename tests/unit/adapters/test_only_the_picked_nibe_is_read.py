"""Two NIBE pumps in one Home Assistant: EffektGuard reads the one whose offset was picked.

It searches Home Assistant by name, and the first match won, whichever pump it was of. The house at
20.5 °C was heated at +10 because the room of the cottage was at 17.5 °C.
"""

from functools import partial

import pytest
from homeassistant.config_entries import SOURCE_USER
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.update_coordinator import UpdateFailed
from pytest_homeassistant.common import MockConfigEntry, async_mock_service

from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter
from custom_components.effektguard.const import (
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_HEAT_PUMP_MODEL,
    CONF_NIBE_ENTITY,
    CONF_NIBE_TEMP_LUX_ENTITY,
    DOMAIN,
    PUMP_ISSUE_ID,
    STARTUP_MAX_GRACE_ATTEMPTS,
)

CELSIUS = {"unit_of_measurement": "°C", "device_class": "temperature"}
OFFSET = "number.{}_heating_offset_climate_system_1"
ROOM = "sensor.{}_room_temperature_bt50"
DEGREE_MINUTES = "number.{}_degree_minutes"
S_SERIES_16_BIT = "number.{}_limit_dm_40019"
RENAMED = "number.{}_gm_now"
TITLES = {S_SERIES_16_BIT: "Degree minutes (16 bit)", RENAMED: "Degree minutes"}
LUX = "switch.{}_temporary_lux"


def _add(hass, made_by, device, entities):
    """Entities of one device: an account of myuplink has all its pumps, nibe_heatpump one each."""
    entry = next(iter(hass.config_entries.async_entries("myuplink")), None)
    if made_by != "myuplink" or not entry:
        entry = MockConfigEntry(domain=made_by)
        entry.add_to_hass(hass)
    made = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(made_by, device)}
    )
    for entity_id, (state, attributes) in entities.items():
        domain, name = entity_id.format(device).split(".")
        er.async_get(hass).async_get_or_create(
            domain,
            made_by,
            name,
            suggested_object_id=name,
            original_name=TITLES.get(entity_id, name.partition("_")[2].replace("_", " ")),
            config_entry=entry,
            device_id=made.id,
        )
        hass.states.async_set(f"{domain}.{name}", state, attributes)


def _add_pump(hass, made_by, device, room, degree_minutes, named=DEGREE_MINUTES):
    pump = {
        "sensor.{}_current_outd_temp_bt1": ("-10", CELSIUS),
        "sensor.{}_heating_medium_supply_bt63": ("35", CELSIUS),
        ROOM: (room, CELSIUS),
        named: (degree_minutes, {}),
        "switch.{}_increased_ventilation": ("off", {}),
        OFFSET: ("0", {"min": -10, "max": 10, "step": 1}),
    }
    if made_by == "myuplink":  # a select in nibe_heatpump, which EffektGuard does not take
        pump[LUX] = ("off", {})
    _add(hass, made_by, device, pump)


@pytest.mark.parametrize(
    ("made_by", "lux"), [("myuplink", LUX.format("house")), ("nibe_heatpump", None)]
)
async def test_a_setup_accepted_as_it_comes_reads_only_the_picked_pump(hass, made_by, lux):
    async_mock_service(hass, "number", "set_value")
    _add_pump(hass, made_by, "cottage", room="17.5", degree_minutes="0")
    _add_pump(hass, made_by, "house", room="20.5", degree_minutes="-1000")

    flows, picked = hass.config_entries.flow, {CONF_HEAT_PUMP_MODEL: "nibe_f750"}
    step = await flows.async_init(DOMAIN, context={"source": SOURCE_USER})
    while step["type"] == "form":
        assert not step["errors"]
        fields = step["data_schema"].schema
        shown = {key: key.description["suggested_value"] for key in fields if key.description}
        shown |= {key: picked[key] for key in fields if key in picked}
        step = await flows.async_configure(step["flow_id"], shown)
        picked = {CONF_NIBE_ENTITY: OFFSET.format("house")}
    await hass.async_block_till_done()

    entry = step["result"]
    assert entry.data[CONF_DEGREE_MINUTES_ENTITY] == DEGREE_MINUTES.format("house")
    assert entry.data[CONF_NIBE_TEMP_LUX_ENTITY] == lux
    found = hass.data[DOMAIN][entry.entry_id].nibe.entity_cache
    assert {name.split(".")[1].split("_")[0] for name in found.values()} == {"house"}
    assert {"outdoor_temp", "supply_temp", "indoor_temp", "increased_ventilation"} <= found.keys()
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize(
    ("made_by", "model", "named", "lux"),
    [
        ("myuplink", "nibe_f750", RENAMED, LUX.format("cottage")),
        ("nibe_heatpump", "nibe_s1155", S_SERIES_16_BIT, None),
    ],
)
async def test_what_an_older_setup_picked_of_the_other_pump_is_not_used(
    hass, made_by, model, named, lux
):
    """The house's room is warm enough for a boost, and the cottage's hot water was switched on."""
    _add_pump(hass, made_by, "cottage", room="17.5", degree_minutes="0", named=named)
    _add_pump(hass, made_by, "house", room="20.5", degree_minutes="-1000", named=named)
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_HEAT_PUMP_MODEL: model,
            CONF_NIBE_ENTITY: OFFSET.format("house"),
            CONF_DEGREE_MINUTES_ENTITY: named.format("cottage"),
            CONF_NIBE_TEMP_LUX_ENTITY: lux,
        },
    )
    entry.add_to_hass(hass)

    assert await hass.config_entries.async_setup(entry.entry_id)

    coordinator = hass.data[DOMAIN][entry.entry_id]
    assert coordinator.data["nibe"].degree_minutes == -1000
    assert coordinator.temp_lux_entity is None
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_reading_that_only_the_other_pump_has_is_missed_aloud(hass):
    """The cottage's was read for it. Without it nothing is controlled, and only the log said so."""
    _add_pump(hass, "myuplink", "cottage", room="20.5", degree_minutes="0")
    _add_pump(hass, "myuplink", "house", room="20.5", degree_minutes="0")
    outdoor = "sensor.house_current_outd_temp_bt1"
    hass.states.async_remove(outdoor)
    er.async_get(hass).async_remove(outdoor)
    data = {CONF_HEAT_PUMP_MODEL: "nibe_f750", CONF_NIBE_ENTITY: OFFSET.format("house")}
    entry = MockConfigEntry(domain=DOMAIN, data=data)
    entry.add_to_hass(hass)
    issue = partial(ir.async_get(hass).async_get_issue, DOMAIN, PUMP_ISSUE_ID)
    assert await hass.config_entries.async_setup(entry.entry_id)
    coordinator = hass.data[DOMAIN][entry.entry_id]

    for _ in range(STARTUP_MAX_GRACE_ATTEMPTS - 1):
        await coordinator._drive_the_pump()
    assert not issue()
    with pytest.raises(UpdateFailed, match="outdoor temperature"):
        await coordinator._drive_the_pump()
    assert issue()

    hass.states.async_set(outdoor, "-10", CELSIUS)
    await coordinator.nibe.discover_entities()
    await coordinator._drive_the_pump()
    assert not issue()
    await hass.config_entries.async_unload(entry.entry_id)


async def test_no_degree_minutes_of_a_pump_that_may_be_another(hass):
    """The picked pump is in myUplink. Its search does not take this name from nibe_heatpump."""
    _add_pump(hass, "nibe_heatpump", "cottage", "20.5", "-100", named=S_SERIES_16_BIT)
    _add_pump(hass, "myuplink", "house", "20.5", "-1500")
    adapter = NibeAdapter(hass, {CONF_NIBE_ENTITY: OFFSET.format("house")})

    await adapter.discover_entities()

    assert adapter.entity_cache["degree_minutes"] == DEGREE_MINUTES.format("house")


@pytest.mark.parametrize(
    ("pump_by", "room_by"),
    [("mqtt", "mqtt"), ("nibe_heatpump", "myuplink")],
    ids=["a thermometer is a device of its own", "the same pump in both integrations"],
)
async def test_a_device_that_may_be_the_pumps_is_still_read(hass, pump_by, room_by):
    _add(hass, room_by, "hall", {ROOM: ("20.5", CELSIUS)})
    _add(hass, pump_by, "house", {OFFSET: ("0", {})})
    adapter = NibeAdapter(hass, {CONF_NIBE_ENTITY: OFFSET.format("house")})

    await adapter.discover_entities()

    assert adapter.entity_cache.get("indoor_temp") == ROOM.format("hall")
