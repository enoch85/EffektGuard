"""The setup of an IVT: its room setting is the control, and what the pump must offer for that."""

from unittest.mock import patch

import pytest
import voluptuous as vol
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry, async_mock_service

from conftest import add_ivt
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import (
    CONF_BASE_ROOM_SETPOINT,
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_HEAT_PUMP_MODEL,
    CONF_NIBE_ENTITY,
    CONF_NIBE_TEMP_LUX_ENTITY,
    DOMAIN,
)
from custom_components.effektguard.coordinator import EffektGuardCoordinator

AIRX_409 = {CONF_HEAT_PUMP_MODEL: "ivt_airx_409"}
A_CURVE_OFFSET = "number.heat_offset_s1_47011"


def flow_for(hass, **data):
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    flow._data.update(data)
    return flow


async def test_an_ivt_is_set_up_by_its_room_setting(hass):
    """Nothing else can be picked, and what the setting reads now is offered as the base."""
    room_setting = add_ivt(hass)["offset"]
    hass.states.async_set(A_CURVE_OFFSET, "0")
    flow = flow_for(hass)

    form = await flow.async_step_model(AIRX_409)
    assert form["step_id"] == "ivt"
    offered = form["data_schema"]({})
    assert offered == {CONF_NIBE_ENTITY: room_setting, CONF_BASE_ROOM_SETPOINT: 20.0}
    with pytest.raises(vol.Invalid):
        form["data_schema"]({CONF_NIBE_ENTITY: A_CURVE_OFFSET})

    form = await flow.async_step_ivt(offered | {CONF_BASE_ROOM_SETPOINT: 21.5})
    assert form["step_id"] == "gespot"
    assert flow._data == AIRX_409 | offered | {CONF_BASE_ROOM_SETPOINT: 21.5}


@pytest.mark.parametrize(
    ("pump", "error", "named"),
    [
        ({"turned_off": ("controller_output",)}, "ivt_entities_missing", "controller_output"),
        ({"turned_off": ("status",)}, "ivt_entities_missing", "status"),
        ({"turned_off": ("heat_demand",)}, "ivt_entities_missing", "heat_demand"),
        ({"operating_mode": "auto"}, "ivt_not_manual", "operating_mode"),
    ],
    ids=["no output", "no status", "no heat demand", "the pump is in auto"],
)
async def test_the_setup_names_what_keeps_effektguard_from_controlling_an_ivt(
    hass, pump, error, named
):
    """The integration adds the controller's output turned off, and a pump may be in auto."""
    ivt = add_ivt(hass, **pump)

    form = await flow_for(hass).async_step_ivt(
        {CONF_NIBE_ENTITY: ivt["offset"], CONF_BASE_ROOM_SETPOINT: 20.0}
    )

    assert (form["step_id"], form["errors"]) == ("ivt", {"base": error})
    assert ivt[named] in form["description_placeholders"].values()


async def test_an_ivt_needs_its_integration_first(hass):
    result = await flow_for(hass).async_step_model(AIRX_409)

    assert (result["type"], result["reason"]) == (FlowResultType.ABORT, "ivt_not_found")


async def suggested_in_the_last_step(flow):
    form = await flow.async_step_optional_sensors()
    return {
        str(field): field.description["suggested_value"]
        for field in form["data_schema"].schema
        if field.description
    }


@pytest.mark.parametrize("its_boost_is", ["on", "turned off", "not there"])
async def test_the_last_step_suggests_nothing_of_another_pump(hass, its_boost_is):
    """A NIBE in the same home: the IVT would be controlled by its degree minutes, and a hot-water
    boost would start on it. Nor of another IVT."""
    a_nibes = {
        CONF_DEGREE_MINUTES_ENTITY: "sensor.f750_degree_minutes_40940",
        CONF_NIBE_TEMP_LUX_ENTITY: "switch.f750_temporary_lux",
    }
    for entity_id in a_nibes.values():
        hass.states.async_set(entity_id, "0")
    add_ivt(hass, gateway="100")
    ivt = add_ivt(hass, turned_off=("hot_water_boost",) if its_boost_is == "turned off" else ())
    if its_boost_is == "not there":
        er.async_get(hass).async_remove(ivt["hot_water_boost"])
    flow = flow_for(hass)
    form = await flow.async_step_model(AIRX_409)
    await flow.async_step_ivt(form["data_schema"]({CONF_NIBE_ENTITY: ivt["offset"]}))

    own = {CONF_NIBE_TEMP_LUX_ENTITY: ivt["hot_water_boost"]} if its_boost_is == "on" else {}
    assert await suggested_in_the_last_step(flow) == own
    f750 = {CONF_HEAT_PUMP_MODEL: "nibe_f750", CONF_NIBE_ENTITY: A_CURVE_OFFSET}
    assert await suggested_in_the_last_step(flow_for(hass, **f750)) == a_nibes


async def test_reconfigure_keeps_the_brand_and_changes_the_base(hass):
    """The pump holds an offset then, so what its room setting reads is not the base."""
    async_mock_service(hass, "number", "set_value")
    stored = AIRX_409 | {
        CONF_NIBE_ENTITY: add_ivt(hass, offset="23.5")["offset"],
        CONF_BASE_ROOM_SETPOINT: 20.0,
    }
    entry = MockConfigEntry(domain=DOMAIN, data=stored)
    entry.add_to_hass(hass)
    with patch.object(EffektGuardCoordinator, "async_config_entry_first_refresh"):
        assert await hass.config_entries.async_setup(entry.entry_id)
        assert hass.data[DOMAIN][entry.entry_id].nibe.held_offset() == 4

        form = await entry.start_reconfigure_flow(hass)
        offered = form["data_schema"]({})
        assert {key: offered[key] for key in stored} == stored
        with pytest.raises(vol.Invalid):
            form["data_schema"]({CONF_HEAT_PUMP_MODEL: "nibe_f750"})

        await hass.config_entries.flow.async_configure(
            form["flow_id"], offered | {CONF_BASE_ROOM_SETPOINT: 21.0}
        )
        await hass.async_block_till_done()
        assert hass.data[DOMAIN][entry.entry_id].nibe.held_offset() == 3
        await hass.config_entries.async_unload(entry.entry_id)
