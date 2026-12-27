"""The IVT adapter: what it reads from bosch_buderus_heating, and what it writes.

The entities are those of the AirX 409 that the adapter was measured on (conftest.IVT_AIRX_409).
"""

import logging
from datetime import timedelta

import pytest
from homeassistant.components.number import NumberDeviceClass, NumberEntity
from homeassistant.const import UnitOfTemperature
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.setup import async_setup_component
from homeassistant.util.unit_system import US_CUSTOMARY_SYSTEM
from pytest_homeassistant.common import MockEntityPlatform, async_mock_service

from conftest import add_ivt
from custom_components.effektguard.adapters.ivt_adapter import IvtAdapter, room_settings
from custom_components.effektguard.const import (
    CONF_BASE_ROOM_SETPOINT,
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_NIBE_ENTITY,
    CONF_POWER_SENSOR_ENTITY,
    IVT_PLATFORM,
    MAX_OFFSET,
    MIN_OFFSET,
)

ADAPTER_LOG = "custom_components.effektguard.adapters.ivt_adapter"


def adapter_of(hass, entity_ids, base=20.0, **config):
    return IvtAdapter(
        hass,
        {CONF_NIBE_ENTITY: entity_ids["offset"], CONF_BASE_ROOM_SETPOINT: base, **config},
    )


@pytest.mark.parametrize("local_only", ["local_only:", ""])
async def test_it_reads_the_pump_whose_room_setting_was_picked(hass, local_only):
    """By unique id, with or without the mark of the local access. The first pump is another one."""
    add_ivt(hass, gateway="100", outdoor_temp="-20.0", supply_temp="60.0", controller_output="99")
    state = await adapter_of(hass, add_ivt(hass, local_only=local_only)).get_current_state()

    assert (state.outdoor_temp, state.supply_temp, state.return_temp) == (5.2, 41.1, 38.4)
    assert state.dhw_top_temp == 43.5
    assert (state.compressor_hz, state.compressor_hz_max) == (25, 100)
    assert (state.is_heating, state.is_hot_water) == (True, False)
    assert state.power_kw == pytest.approx(0.962) and not state.power_is_estimated
    assert state.current_offset == 0
    assert not state.indoor_temp_valid


@pytest.mark.parametrize(
    ("target", "supply", "output", "degree_minutes"),
    [
        pytest.param("37.0", "28.2", "45", -240, id="the compressor starts"),
        pytest.param("37.0", "41.4", "2", -43, id="the compressor stops"),
        pytest.param("42.0", "41.3", "10", -62, id="the room setting is raised"),
    ],
)
async def test_degree_minutes_are_the_debt_in_the_controllers_output(
    hass, target, supply, output, degree_minutes
):
    """Rows of the pump's own log, 24 December 2026."""
    ivt = add_ivt(hass, supply_setpoint=target, supply_temp=supply, controller_output=output)
    state = await adapter_of(hass, ivt).get_current_state()

    assert state.degree_minutes == pytest.approx(degree_minutes, abs=1)


async def test_the_supply_that_the_pump_aims_at_is_read_beside_the_measured_one(hass):
    ivt = add_ivt(hass, supply_setpoint="34.0", supply_temp="40.2")
    state = await adapter_of(hass, ivt).get_current_state()

    assert (state.supply_temp, state.supply_target) == (40.2, 34.0)


async def test_a_target_that_no_pump_can_have_is_not_read(hass):
    """Neither for the degree minutes nor, where the owner picked a sensor for those, at all."""
    ivt = add_ivt(hass, supply_setpoint="999.0")
    hass.states.async_set("sensor.my_degree_minutes", "-321")

    with pytest.raises(UpdateFailed, match="degree minutes"):
        await adapter_of(hass, ivt).get_current_state()
    own = adapter_of(hass, ivt, **{CONF_DEGREE_MINUTES_ENTITY: "sensor.my_degree_minutes"})
    assert (await own.get_current_state()).supply_target is None


@pytest.mark.parametrize(
    ("target", "rows"),
    [
        pytest.param(
            "37.0",
            [
                (0, "dhw", "dhw", "25.6", "83", -476),
                (32, "dhw", "dhw", "24.2", "100", -580),
                (3, "dhw", "dhw", "24.1", "38", -618),  # the demand is not read again yet
                (2, "dhw", "ch", "24.1", "38", -644),
                (2, "heating", "ch", "37.9", "38", -656),  # nor is the output here
                (1, "heating", "ch", "37.6", "100", -671),
            ],
            id="it keeps the debt",
        ),
        pytest.param(
            "38.0",
            [
                (0, "dhw", "dhw", "28.8", "79", -464),
                (5, "dhw", "ch", "47.2", "37", -464),
                (5, "heating", "ch", "38.8", "37", -439),
                (1 / 6, "heating", "ch", "38.8", "37", -439),  # ten seconds later
                (5, "heating", "ch", "40.0", "36", -254),
            ],
            id="it drops a part of it",
        ),
    ],
)
async def test_degree_minutes_go_on_while_the_pump_changes_over_from_hot_water(
    hass, freezer, target, rows
):
    """Rows of the pump's own log after two hot-water charges, 25 December 2026."""
    adapter = adapter_of(hass, add_ivt(hass))
    for minutes, status, heat_demand, supply, output, degree_minutes in rows:
        freezer.tick(timedelta(minutes=minutes))
        words = {"status": status, "heat_demand": heat_demand}
        add_ivt(hass, supply_setpoint=target, supply_temp=supply, controller_output=output, **words)
        state = await adapter.get_current_state()
        assert state.degree_minutes == degree_minutes


async def test_every_jump_waits_for_itself(hass, freezer):
    """What another jump has waited does not count, whether that one was believed or not."""
    adapter = adapter_of(hass, add_ivt(hass))
    for minutes, output, degree_minutes in (
        (0, "45", -300),
        (1, "75", -300),  # a jump down
        (3, "15", -300),  # one up, when the first would be believed
        (3, "75", -300),  # and down again
        (3, "95", -633),  # it has lasted
        (1 / 60, "70", -633),  # the next one
    ):
        freezer.tick(timedelta(minutes=minutes))
        add_ivt(hass, supply_setpoint="40.0", supply_temp="40.0", controller_output=output)
        assert (await adapter.get_current_state()).degree_minutes == degree_minutes


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [
                (0, "32.0", "30.1", "44", -280),
                (5, "32.0", "39.1", "90", -280),
                (5, "32.0", "49.0", "71", -280),
                (5, "17.0", "46.7", "37", -280),
                (5, "17.0", "43.7", "19", -280),
                (5, "17.0", "42.6", "1", -181),
            ],
            id="the pump's own log, 26 December 2026, from 22:24 UTC",
        ),
        pytest.param(
            [(0, "32.0", "30.1", "44", -280), (25, "17.0", "42.6", "1", -181)],
            id="the same with a gap",
        ),
        pytest.param(
            [
                (0, "40.0", "40.0", "45", -300),
                (5, "40.0", "45.0", "90", -300),
                (5, "40.0", "40.6", "90", -300),
                (5, "40.0", "40.5", "90", -297),
                (5, "40.0", "40.5", "90", -603),
            ],
            id="the pump keeps it when the supply is back at its target",
        ),
        pytest.param(
            [
                (0, "40.0", "40.0", "45", -300),
                (5, "40.0", "45.0", "90", -300),
                (10, "40.0", "40.0", "90", -275),
                (15, "40.0", "45.0", "90", -275),
                (1, "40.0", "45.0", "90", -634),
            ],
            id="the last reading is stale",
        ),
    ],
)
async def test_a_jump_down_is_no_debt_while_the_supply_is_over_its_target(hass, freezer, rows):
    """The compressor starts with the heater's count nearly full: the output is 100 % at once."""
    adapter = adapter_of(hass, add_ivt(hass))
    for minutes, target, supply, output, degree_minutes in rows:
        freezer.tick(timedelta(minutes=minutes))
        add_ivt(hass, supply_setpoint=target, supply_temp=supply, controller_output=output)
        assert (await adapter.get_current_state()).degree_minutes == degree_minutes


@pytest.mark.parametrize("since", [None, 31], ids=["a start", "a gap"])
async def test_a_change_over_goes_on_from_a_fresh_reading_only(hass, freezer, since):
    adapter = adapter_of(hass, add_ivt(hass))
    if since:
        await adapter.get_current_state()
        freezer.tick(timedelta(minutes=since))
    add_ivt(hass, status="dhw", heat_demand="ch", controller_output="38")

    with pytest.raises(UpdateFailed, match="degree minutes"):
        await adapter.get_current_state()


async def test_no_time_passes_when_the_clock_is_set(hass, freezer, monkeypatch):
    monkeypatch.setattr(f"{IvtAdapter.__module__}.monotonic", lambda: 0.0)
    adapter = adapter_of(hass, add_ivt(hass))
    before = await adapter.get_current_state()
    for minutes in (20, -40):
        freezer.tick(timedelta(minutes=minutes))
        add_ivt(hass, status="dhw", heat_demand="ch", controller_output="38")
        assert (await adapter.get_current_state()).degree_minutes == before.degree_minutes


@pytest.mark.parametrize("unread", ["turned off", "stale", "unavailable", "unknown"])
@pytest.mark.parametrize(
    ("key", "status", "degree_minutes"),
    [
        ("status", "heating", None),
        ("heat_demand", "dhw", None),
        ("heat_demand", "heating", -101),
        ("heat_demand", "off", -101),
    ],
)
async def test_the_output_is_not_read_without_the_words_that_say_what_it_means(
    hass, freezer, key, status, degree_minutes, unread
):
    """The heat demand tells only on hot water: is the pump changing over?"""
    words = {"status": status, "heat_demand": "dhw"}
    if unread == "stale":
        add_ivt(hass, **words)
        freezer.tick(timedelta(minutes=31))
    left_out = (key,) if unread in ("turned off", "stale") else ()
    ivt = add_ivt(hass, turned_off=left_out, **words | {key: unread})
    adapter = adapter_of(hass, ivt)
    await adapter.discover_entities()

    assert await adapter._read_degree_minutes() == degree_minutes


async def test_a_degree_minute_sensor_that_the_owner_picked_comes_first(hass):
    """It needs none of the pump's words."""
    hass.states.async_set("sensor.my_degree_minutes", "-321")
    ivt = add_ivt(hass, status="unavailable")
    adapter = adapter_of(hass, ivt, **{CONF_DEGREE_MINUTES_ENTITY: "sensor.my_degree_minutes"})
    state = await adapter.get_current_state()

    assert state.degree_minutes == -321
    assert (state.is_heating, state.is_hot_water) == (False, None)


async def test_without_the_controllers_output_nothing_is_controlled(hass, caplog):
    """The integration adds it turned off. The log names it: degree minutes are no entity here."""
    ivt = add_ivt(hass, turned_off=("controller_output",))

    with pytest.raises(UpdateFailed, match="degree minutes"):
        await adapter_of(hass, ivt).get_current_state()
    assert ivt["controller_output"] in caplog.text


@pytest.mark.parametrize("base", [19.5, 20.0])
async def test_every_offset_is_a_room_setting_that_reads_back_as_that_offset(hass, base):
    """One step is 0.9 C. The pump takes half degrees, so the room setting is rounded to them."""
    ivt = add_ivt(hass)
    calls = async_mock_service(hass, "number", "set_value")
    settings = {}
    for offset in range(int(MIN_OFFSET), int(MAX_OFFSET) + 1):
        adapter = adapter_of(hass, ivt, base)
        assert await adapter.set_curve_offset(offset, force_write=True) == offset
        value = settings[offset] = calls[-1].data["value"]
        held = hass.states.get(ivt["offset"])
        hass.states.async_set(ivt["offset"], str(value), held.attributes)

        assert calls[-1].data["entity_id"] == ivt["offset"]
        assert adapter.held_offset() == offset
        assert abs(value - (base + 0.9 * offset)) <= 0.25 and value % 0.5 == 0

    assert [settings[offset] - base for offset in (-10, -3, 0, 1, 3, 10)] == [
        -9,
        -2.5,
        0,
        1,
        2.5,
        9,
    ]


async def test_an_offset_stops_at_the_room_settings_own_limit(hass):
    ivt = add_ivt(hass)
    calls = async_mock_service(hass, "number", "set_value")

    assert await adapter_of(hass, ivt, base=25.0).set_curve_offset(MAX_OFFSET) == 5
    assert calls[-1].data["value"] == 29.5


class RoomSetting(NumberEntity):
    """The pump's room setting as an entity of its own, for Home Assistant's number service."""

    _attr_unique_id = "101:heatingCircuits:hc1:manualRoomSetpoint:control"
    _attr_device_class = NumberDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_native_value, _attr_native_min_value, _attr_native_max_value = 20.0, 5.0, 30.0

    async def async_set_native_value(self, value):
        self._attr_native_value = value
        self.async_write_ha_state()


async def test_a_home_assistant_in_fahrenheit_holds_the_same_room_setting(hass):
    """It shows the setting and its limits in °F, and expects the new setting in °F."""
    hass.config.units = US_CUSTOMARY_SYSTEM
    await async_setup_component(hass, "number", {})
    ivt = add_ivt(hass)
    hass.states.async_remove(ivt["offset"])
    room_setting = RoomSetting()
    platform = MockEntityPlatform(hass, domain="number", platform_name=IVT_PLATFORM)
    await platform.async_add_entities([room_setting])
    adapter = adapter_of(hass, ivt, base=23.5)

    for asked, held, setting in ((1, 1, 24.5), (MAX_OFFSET, 7, 30.0), (0, 0, 23.5)):
        assert await adapter.set_curve_offset(asked, force_write=True) == held
        assert room_setting.native_value == pytest.approx(setting)
        assert adapter.held_offset() == held
    assert room_settings(hass) == {ivt["offset"]: 23.5}


@pytest.mark.parametrize(
    ("word", "heats_the_house", "heats_hot_water"),
    [
        ("heating", True, False),
        ("dhw", False, True),
        ("defrost", True, None),
        ("startup", True, None),
        ("off", False, False),
        ("cooling", False, False),
        ("a word of a later version", False, None),
    ],
)
async def test_the_status_word_says_what_the_compressor_serves(
    hass, word, heats_the_house, heats_hot_water
):
    """A start and a defrost do not say it, so nothing may judge the compressor on them."""
    ivt = add_ivt(hass, status=word, heat_demand="dhw")
    state = await adapter_of(hass, ivt).get_current_state()

    assert (state.is_heating, state.is_hot_water) == (heats_the_house, heats_hot_water)


async def test_the_pumps_power_is_its_own_measurement(hass):
    """Compressor and heater, in kW. The house's meter is never the pump's power."""
    hass.states.async_set("sensor.house", "8.5", {"unit_of_measurement": "kW"})
    house = {CONF_POWER_SENSOR_ENTITY: "sensor.house"}
    ivt = add_ivt(hass, compressor_power="1400", immersion_power="3000")
    adapter = adapter_of(hass, ivt, **house)
    state = await adapter.get_current_state()
    assert state.power_kw == adapter.pump_power_kw(state) == pytest.approx(4.4)
    assert state.immersion_power_kw == pytest.approx(3.0)

    add_ivt(hass, compressor_power="1400", immersion_power="unavailable")
    state = await adapter.get_current_state()
    assert (state.power_kw, state.power_is_estimated) == (None, False)


async def test_one_warning_each_time_the_pump_leaves_manual_mode(hass, freezer, caplog):
    """Its room setting stays writable then, and does nothing. The mode is a setting: never stale."""
    ivt = add_ivt(hass)
    adapter = adapter_of(hass, ivt)
    warnings = []
    for mode in ("manual", "auto", "auto", "manual", "unavailable", "off"):
        hass.states.async_set(ivt["operating_mode"], mode)
        freezer.tick(timedelta(minutes=31))
        for state in hass.states.async_all():
            if state.entity_id != ivt["operating_mode"]:
                hass.states.async_set(state.entity_id, state.state, state.attributes)
        caplog.clear()
        await adapter.get_current_state()
        warnings += [
            mode
            for name, level, text in caplog.record_tuples
            if name == ADAPTER_LOG and level == logging.WARNING and ivt["operating_mode"] in text
        ]

    assert warnings == ["auto", "off"]
