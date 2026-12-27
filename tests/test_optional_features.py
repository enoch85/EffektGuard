"""Tests for optional features and auto-detection."""

import pytest
from unittest.mock import MagicMock, patch
from homeassistant.config_entries import SOURCE_USER
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry, async_mock_service

from conftest import make_mock_async_all
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import (
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_HEAT_PUMP_MODEL,
    CONF_NIBE_ENTITY,
    CONF_POWER_SENSOR_ENTITY,
    DOMAIN,
)

# Entity, integration, whose, and its title in NIBE's list
OFFSET = ("number.heat_offset_s1_47011", "nibe_heatpump", "the pump", "Heat Offset S1")
SETTING = (
    "sensor.smart_energy_source_energy_source_prio_7_start_dm_41393",
    "nibe_heatpump",
    "the pump",
    "Smart energy source, energy source prio 7, start DM",
)
COOLING = ("number.cool_degree_minutes_44266", "nibe_heatpump", "the pump", "Cool Degree Minutes")
FROM_32_BITS = (
    "number.degree_minutes_32_bit_40940",
    "nibe_heatpump",
    "the pump",
    "Degree Minutes (32 bit)",
)
FROM_16_BITS = ("number.limit_dm_40019", "nibe_heatpump", "the pump", "Degree minutes (16 bit)")
OLD_TITLE = ("number.limit_dm_40019", "nibe_heatpump", "the pump", "Limit DM")
OF_ANOTHER_PUMP = (
    "number.degree_minutes_40012",
    "nibe_heatpump",
    "another pump",
    "Degree minutes (32 bit)",
)
HELPER = ("sensor.degree_minutes_maximum", "statistics", "a helper", "Degree minutes maximum")
MYUPLINK_GM = ("sensor.cooling_gm_now", "myuplink", "a pump called Cooling", "GM now")
MYUPLINK_DM = ("sensor.cooling_dm_now", "myuplink", "a pump called Cooling", "DM now")


@pytest.fixture
def mock_hass():
    """Create mock Home Assistant instance."""
    hass = MagicMock(spec=HomeAssistant)

    # Initialize hass.data for entity registry
    hass.data = {}
    # Add mock entity_registry to prevent KeyError
    hass.data["entity_registry"] = MagicMock()

    # Initialize hass.config for storage manager
    hass.config = MagicMock()
    hass.config.config_dir = "/tmp/test_config"

    # Initialize hass.bus for event system
    hass.bus = MagicMock()

    # Create mock states object
    mock_states_obj = MagicMock()
    hass.states = mock_states_obj

    # Mock states for discovery
    mock_states = {}

    # NIBE entities
    mock_states["sensor.nibe_gradminuter_bt1"] = MagicMock(
        entity_id="sensor.nibe_gradminuter_bt1",
        state="100",
        attributes={},
    )
    mock_states["sensor.myuplink_degree_minutes"] = MagicMock(
        entity_id="sensor.myuplink_degree_minutes",
        state="-50",
        attributes={},
    )

    # Power sensors
    mock_states["sensor.house_power"] = MagicMock(
        entity_id="sensor.house_power",
        state="3500",
        attributes={
            "device_class": "power",
            "unit_of_measurement": "W",
        },
    )
    mock_states["sensor.nibe_power"] = MagicMock(
        entity_id="sensor.nibe_power",
        state="2000",
        attributes={
            "device_class": "power",
            "unit_of_measurement": "W",
        },
    )
    mock_states["sensor.random_sensor"] = MagicMock(
        entity_id="sensor.random_sensor",
        state="100",
        attributes={
            "device_class": "power",
            "unit_of_measurement": "kW",
        },
    )

    # Weather entity
    mock_states["weather.home"] = MagicMock(
        entity_id="weather.home",
        state="sunny",
        attributes={"forecast": [{"datetime": "2025-10-14T12:00:00", "temperature": 15}] * 24},
    )

    # Spot price entity
    mock_states["sensor.gespot_current_price"] = MagicMock(
        entity_id="sensor.gespot_current_price",
        state="0.50",
        attributes={},
    )

    def mock_get_state(entity_id):
        return mock_states.get(entity_id)

    mock_states_obj.async_all = make_mock_async_all(mock_states)
    mock_states_obj.get = mock_get_state

    return hass


class TestOptionalFeaturesDiscovery:
    """Test auto-detection of optional features."""

    async def test_discover_degree_minutes_swedish(self, mock_hass):
        """Test discovery of Swedish gradminuter sensor."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        entities = config_flow._discover_degree_minutes_entities()

        assert len(entities) == 2
        assert "sensor.nibe_gradminuter_bt1" in entities
        assert "sensor.myuplink_degree_minutes" in entities

    async def test_discover_no_degree_minutes(self, monkeypatch):
        """Test when no degree minutes sensor exists."""
        hass = MagicMock(spec=HomeAssistant)
        mock_states_obj = MagicMock()
        hass.states = mock_states_obj
        # Return list of state objects, not tuples
        mock_states_obj.async_all = lambda domain_filter=None: [
            MagicMock(entity_id="sensor.temperature")
        ]
        registry = MagicMock()
        registry.async_get = lambda entity_id: None
        monkeypatch.setattr("homeassistant.helpers.entity_registry.async_get", lambda h: registry)

        config_flow = EffektGuardConfigFlow()
        config_flow.hass = hass

        entities = config_flow._discover_degree_minutes_entities()

        assert len(entities) == 0

    @pytest.mark.parametrize(
        "entities, found",
        [
            pytest.param([SETTING, COOLING, FROM_32_BITS], [FROM_32_BITS], id="F1155"),
            pytest.param([COOLING, FROM_32_BITS], [FROM_32_BITS], id="only cooling's before it"),
            pytest.param([SETTING, FROM_16_BITS], [FROM_16_BITS], id="S1155, only 40019 on"),
            pytest.param([SETTING, HELPER, FROM_32_BITS], [FROM_32_BITS], id="a helper between"),
            pytest.param([SETTING, OF_ANOTHER_PUMP], [], id="another pump's"),
            pytest.param([SETTING], [], id="only settings"),
            pytest.param([OLD_TITLE], [OLD_TITLE], id="40019 in an older list"),
            pytest.param([HELPER, SETTING, FROM_32_BITS], None, id="no setting is first"),
            pytest.param([OF_ANOTHER_PUMP, FROM_32_BITS], None, id="two pumps, no setting"),
            pytest.param([MYUPLINK_GM, MYUPLINK_DM], None, id="MyUplink"),
        ],
    )
    async def test_a_setting_of_nibe_heatpump_is_not_suggested(self, hass, entities, found):
        """What the last step suggests is the first, and accepted it goes before everything else.

        Without a setting in the first place it is what the names find, in their order."""
        registry, pumps = er.async_get(hass), {}
        for entity_id, platform, pump, title in [OFFSET, *entities]:
            if pump not in pumps:
                pumps[pump] = MockConfigEntry(domain=platform)
                pumps[pump].add_to_hass(hass)
            domain, name = entity_id.split(".")
            registry.async_get_or_create(
                domain,
                platform,
                name,
                suggested_object_id=name,
                original_name=title,
                config_entry=pumps[pump],
            )
            hass.states.async_set(entity_id, "0")
        config_flow = EffektGuardConfigFlow()
        config_flow.hass, config_flow._data = hass, {CONF_NIBE_ENTITY: OFFSET[0]}

        expected = entities if found is None else found
        assert config_flow._discover_degree_minutes_entities() == [e[0] for e in expected]


class TestOptionalSensorsConfigFlow:
    """Test config flow for optional sensors step."""

    async def test_optional_sensors_step_with_auto_detect(self, mock_hass):
        """Test optional sensors step with auto-detection."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            "nibe_entity": "sensor.nibe_outdoor_temp",
            "gespot_entity": "sensor.gespot_current_price",
            "weather_entity": "weather.home",
        }

        result = await config_flow.async_step_optional_sensors()

        assert result["type"] == "form"
        assert result["step_id"] == "optional_sensors"

        # Check description placeholders show auto-detection
        placeholders = result["description_placeholders"]
        assert "detected" in placeholders["dm_detected"].lower()

        # The degree minutes are suggested. The meter is the owner's to pick: one in the house may
        # measure a washing machine
        suggested = {str(key): key.description for key in result["data_schema"].schema}
        assert suggested[CONF_DEGREE_MINUTES_ENTITY] is not None
        assert suggested[CONF_POWER_SENSOR_ENTITY] is None

    async def test_optional_sensors_step_submit(self, mock_hass):
        """Test submitting optional sensors step."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            "nibe_entity": "sensor.nibe_outdoor_temp",
            "gespot_entity": "sensor.gespot_current_price",
        }

        with patch.object(config_flow, "async_create_entry") as mock_create:
            mock_create.return_value = {"type": "create_entry"}

            result = await config_flow.async_step_optional_sensors(
                user_input={
                    CONF_DEGREE_MINUTES_ENTITY: "sensor.nibe_gradminuter_bt1",
                    CONF_POWER_SENSOR_ENTITY: "sensor.house_power",
                }
            )

            assert mock_create.called
            assert config_flow._data[CONF_DEGREE_MINUTES_ENTITY] == "sensor.nibe_gradminuter_bt1"
            assert config_flow._data[CONF_POWER_SENSOR_ENTITY] == "sensor.house_power"

    async def test_optional_sensors_step_skip(self, mock_hass):
        """Test skipping optional sensors (both None)."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            "nibe_entity": "sensor.nibe_outdoor_temp",
            "gespot_entity": "sensor.gespot_current_price",
        }

        with patch.object(config_flow, "async_create_entry") as mock_create:
            mock_create.return_value = {"type": "create_entry"}

            result = await config_flow.async_step_optional_sensors(
                user_input={
                    CONF_DEGREE_MINUTES_ENTITY: None,
                    CONF_POWER_SENSOR_ENTITY: None,
                }
            )

            assert mock_create.called
            assert config_flow._data.get(CONF_DEGREE_MINUTES_ENTITY) is None
            assert config_flow._data.get(CONF_POWER_SENSOR_ENTITY) is None


async def test_a_setup_accepted_as_it_comes_reads_the_pumps_own_degree_minutes(hass):
    """An F1155's setting "... start DM" comes first and stands still. Suggested, it was accepted."""
    async_mock_service(hass, "number", "set_value")
    registry, pump = er.async_get(hass), MockConfigEntry(domain="nibe_heatpump")
    pump.add_to_hass(hass)
    celsius = {"unit_of_measurement": "°C", "device_class": "temperature"}
    limits = {"min": -10, "max": 10, "step": 1}
    for entity_id, title, state, attributes in (
        (SETTING[0], SETTING[3], "0", {}),
        ("sensor.bt1_outdoor_temperature_40004", "BT1 Outdoor Temperature", "-10", celsius),
        ("sensor.bt2_supply_temp_s1_40008", "BT2 Supply temp S1", "35", celsius),
        (FROM_32_BITS[0], FROM_32_BITS[3], "-1000", {}),
        (OFFSET[0], OFFSET[3], "0", limits),
    ):
        domain, name = entity_id.split(".")
        registry.async_get_or_create(
            domain,
            "nibe_heatpump",
            name,
            suggested_object_id=name,
            original_name=title,
            config_entry=pump,
        )
        hass.states.async_set(entity_id, state, attributes)

    flows, picked = hass.config_entries.flow, {CONF_HEAT_PUMP_MODEL: "nibe_f1155"}
    step = await flows.async_init(DOMAIN, context={"source": SOURCE_USER})
    while step["type"] == "form":
        assert not step["errors"]
        fields = step["data_schema"].schema
        shown = {key: key.description["suggested_value"] for key in fields if key.description}
        shown |= {key: picked[key] for key in fields if key in picked}
        step = await flows.async_configure(step["flow_id"], shown)
        picked = {CONF_NIBE_ENTITY: OFFSET[0]}
    await hass.async_block_till_done()

    entry = step["result"]
    assert entry.data[CONF_DEGREE_MINUTES_ENTITY] == FROM_32_BITS[0]
    assert hass.data[DOMAIN][entry.entry_id].data["nibe"].degree_minutes == -1000
    await hass.config_entries.async_unload(entry.entry_id)


class TestOptionalFeaturesStatusSensor:
    """Test optional features status sensor."""

    def test_optional_features_sensor_exists(self):
        """Test that optional features status sensor is defined."""
        from custom_components.effektguard.sensor import SENSORS

        sensor_keys = [s.key for s in SENSORS]
        assert "optional_features_status" in sensor_keys

    def test_optional_features_sensor_attributes(self):
        """Test optional features sensor has correct attributes."""
        from custom_components.effektguard.sensor import SENSORS

        sensor = next(s for s in SENSORS if s.key == "optional_features_status")

        # Name is resolved by HA from the translation_key, not a hardcoded English name.
        assert sensor.translation_key == "optional_features_status"
        assert sensor.icon == "mdi:feature-search-outline"
        assert sensor.value_fn is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
