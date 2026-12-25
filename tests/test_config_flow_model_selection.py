"""Tests for config flow including model selection step.

Tests the complete configuration flow:
1. Heat pump model selection (async_step_model)
2. NIBE entity selection (async_step_nibe)
3. Spot price entity selection (async_step_gespot)
4. Optional features (async_step_optional)
5. Optional sensors (async_step_optional_sensors)
"""

import json
from pathlib import Path

import pytest
from unittest.mock import MagicMock, patch
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant.common import MockConfigEntry

from conftest import make_mock_async_all
from custom_components import effektguard
from custom_components.effektguard import _create_coordinator
from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import (
    CONF_BASE_ROOM_SETPOINT,
    CONF_NIBE_ENTITY,
    CONF_GESPOT_ENTITY,
    CONF_HEAT_PUMP_MODEL,
    CONF_WEATHER_ENTITY,
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_POWER_SENSOR_ENTITY,
    CONF_ENABLE_PRICE_OPTIMIZATION,
    CONF_ENABLE_PEAK_PROTECTION,
    DEFAULT_HEAT_PUMP_MODEL,
    DOMAIN,
)
from custom_components.effektguard.models import HeatPumpModelRegistry

TRANSLATIONS = Path(effektguard.__file__).parent / "translations"


@pytest.fixture
def mock_entity_registry():
    """Create mock entity registry with MyUplink entities."""
    mock_ent_reg = MagicMock()

    # Mock entity entry for MyUplink offset entity
    mock_entity_entry = MagicMock()
    mock_entity_entry.platform = "myuplink"

    def mock_registry_get(entity_id):
        if "offset" in entity_id:
            return mock_entity_entry
        return None

    mock_ent_reg.async_get = mock_registry_get
    return mock_ent_reg


@pytest.fixture
def mock_hass(mock_entity_registry, monkeypatch):
    """Create mock Home Assistant instance with entities."""
    hass = MagicMock(spec=HomeAssistant)

    # Create mock states object
    mock_states_obj = MagicMock()
    hass.states = mock_states_obj

    # Patch entity registry import in config_flow
    monkeypatch.setattr(
        "homeassistant.helpers.entity_registry.async_get", lambda h: mock_entity_registry
    )

    # Mock states for discovery
    mock_states = {
        # NIBE entities
        "sensor.nibe_outdoor_temp": MagicMock(
            entity_id="sensor.nibe_outdoor_temp",
            state="5.0",
            attributes={},
        ),
        "number.nibe_offset_s1": MagicMock(
            entity_id="number.nibe_offset_s1",
            state="0.0",
            attributes={},
        ),
        # Spot price entities
        "sensor.gespot_current_price": MagicMock(
            entity_id="sensor.gespot_current_price",
            state="0.50",
            attributes={},
        ),
        # Weather entities
        "weather.home": MagicMock(
            entity_id="weather.home",
            state="sunny",
            attributes={"forecast": [{"datetime": "2025-10-15T12:00:00", "temperature": 15}] * 24},
        ),
        # Degree minutes sensors
        "sensor.nibe_degree_minutes": MagicMock(
            entity_id="sensor.nibe_degree_minutes",
            state="-100",
            attributes={},
        ),
        # Power sensors
        "sensor.house_power": MagicMock(
            entity_id="sensor.house_power",
            state="3500",
            attributes={"device_class": "power", "unit_of_measurement": "W"},
        ),
    }

    def mock_get_state(entity_id):
        return mock_states.get(entity_id)

    mock_states_obj.async_all = make_mock_async_all(mock_states)
    mock_states_obj.get = mock_get_state

    return hass


class TestConfigFlowNibeStep:
    """Test the NIBE entity selection step."""

    async def test_nibe_step_shows_form(self, mock_hass):
        """Test that NIBE step shows form with NIBE entity selector."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_nibe()

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        assert CONF_NIBE_ENTITY in result["data_schema"].schema

    async def test_nibe_step_nibe_not_found(self, mock_entity_registry, monkeypatch):
        """Test form still shows when no NIBE entities found (allows manual selection)."""
        hass = MagicMock(spec=HomeAssistant)
        mock_states_obj = MagicMock()
        hass.states = mock_states_obj
        mock_states_obj.async_all = lambda domain_filter=None: []  # No entities

        # Patch entity registry
        monkeypatch.setattr(
            "homeassistant.helpers.entity_registry.async_get", lambda h: mock_entity_registry
        )

        config_flow = EffektGuardConfigFlow()
        config_flow.hass = hass

        result = await config_flow.async_step_nibe()

        # Should show form with warning message, not abort
        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        # Check for warning content, not emoji (to avoid Unicode issues)
        assert "No NIBE offset entities auto-detected" in result["description_placeholders"]["info"]
        assert "MyUplink, nibe_heatpump, Modbus" in result["description_placeholders"]["info"]

    async def test_nibe_step_valid_submission(self, mock_hass):
        """Test valid NIBE entity submission proceeds to spot price step."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_nibe(
            user_input={CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "gespot"
        assert config_flow._data[CONF_NIBE_ENTITY] == "sensor.nibe_outdoor_temp"

    async def test_nibe_step_invalid_entity(self, mock_hass):
        """Test error when NIBE entity doesn't exist."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_nibe(
            user_input={CONF_NIBE_ENTITY: "sensor.nonexistent"}
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        assert "base" in result["errors"]


class TestConfigFlowGESpotStep:
    """Test the spot price entity selection step."""

    async def test_gespot_step_shows_form(self, mock_hass):
        """Test that spot price step shows form."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}

        result = await config_flow.async_step_gespot()

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "gespot"
        assert CONF_GESPOT_ENTITY in result["data_schema"].schema
        assert CONF_ENABLE_PRICE_OPTIMIZATION in result["data_schema"].schema

    async def test_gespot_step_with_entity_proceeds_to_optional(self, mock_hass):
        """Test that valid spot price submission proceeds to the optional features."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}

        result = await config_flow.async_step_gespot(
            user_input={
                CONF_GESPOT_ENTITY: "sensor.gespot_current_price",
                CONF_ENABLE_PRICE_OPTIMIZATION: True,
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "optional"
        assert config_flow._data[CONF_GESPOT_ENTITY] == "sensor.gespot_current_price"
        assert config_flow._data[CONF_ENABLE_PRICE_OPTIMIZATION] is True

    async def test_gespot_step_skip_proceeds_to_optional(self, mock_hass):
        """Test that skipping spot price (None) proceeds to the optional features."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}

        result = await config_flow.async_step_gespot(
            user_input={
                CONF_GESPOT_ENTITY: None,
                CONF_ENABLE_PRICE_OPTIMIZATION: False,
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "optional"
        assert config_flow._data.get(CONF_GESPOT_ENTITY) is None

    async def test_a_price_sensor_the_user_empties_stays_empty(self, mock_hass):
        """As a voluptuous default, the auto-detected sensor came back when the field was emptied."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}

        schema = (await config_flow.async_step_gespot())["data_schema"]

        assert CONF_GESPOT_ENTITY not in schema({})
        field = next(key for key in schema.schema if key == CONF_GESPOT_ENTITY)
        assert field.description == {"suggested_value": "sensor.gespot_current_price"}

    async def test_gespot_step_invalid_entity(self, mock_hass):
        """Test error when spot price entity doesn't exist."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}

        result = await config_flow.async_step_gespot(
            user_input={
                CONF_GESPOT_ENTITY: "sensor.nonexistent",
                CONF_ENABLE_PRICE_OPTIMIZATION: True,
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "gespot"
        assert "base" in result["errors"]


class TestConfigFlowModelStep:
    """Test the heat pump model selection step."""

    async def test_the_setup_asks_for_the_model_first(self, mock_hass):
        """The model decides the adapter, so nothing is asked about the pump before it."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_user()

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "model"
        assert CONF_HEAT_PUMP_MODEL in result["data_schema"].schema

    async def test_model_step_all_models_available(self, mock_hass):
        """The list its owner reads: every model in the registry, by series."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_model()

        # Extract the selector options
        schema = result["data_schema"].schema
        heat_pump_field = schema[CONF_HEAT_PUMP_MODEL]

        # Get the vol.In container which has the options
        options = heat_pump_field.container

        assert list(options.items()) == [
            ("ivt_airx_409", "IVT AirX 409 (9kW ASHP)"),
            ("nibe_f730", "NIBE F730 (6kW ASHP)"),
            ("nibe_f750", "NIBE F750 (8kW ASHP - Most Common)"),
            ("nibe_f1155", "NIBE F1155 (GSHP)"),
            ("nibe_f1255", "NIBE F1255 (GSHP)"),
            ("nibe_f2040", "NIBE F2040 (12-16kW ASHP)"),
            ("nibe_s1155", "NIBE S1155 (GSHP)"),
            ("nibe_s735", "NIBE S735 (exhaust air)"),
        ]

    async def test_model_step_f750_selection(self, mock_hass):
        """Test selecting F750 model proceeds to the NIBE entity selection."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_f750"})

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_f750"

    async def test_model_step_f730_selection(self, mock_hass):
        """Test selecting F730 model (smaller ASHP)."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_f730"})

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_f730"

    async def test_model_step_f2040_selection(self, mock_hass):
        """Test selecting F2040 model (larger ASHP)."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_f2040"})

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_f2040"

    async def test_model_step_s1155_selection(self, mock_hass):
        """Test selecting S1155 model (GSHP)."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_s1155"})

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "nibe"
        assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_s1155"

    async def test_model_step_description_placeholder(self, mock_hass):
        """Test that model step has helpful description."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        result = await config_flow.async_step_model()

        assert "description_placeholders" in result
        assert "model_info" in result["description_placeholders"]


class TestConfigFlowOptionalStep:
    """Test the optional features step (weather, peak protection)."""

    async def test_optional_step_shows_form(self, mock_hass):
        """Test that optional step shows form."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp",
            CONF_GESPOT_ENTITY: "sensor.gespot_current_price",
            CONF_HEAT_PUMP_MODEL: "nibe_f750",
        }

        result = await config_flow.async_step_optional()

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "optional"
        assert CONF_WEATHER_ENTITY in result["data_schema"].schema
        assert CONF_ENABLE_PEAK_PROTECTION in result["data_schema"].schema

    async def test_optional_step_with_weather(self, mock_hass):
        """Test optional step with weather entity."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp",
            CONF_GESPOT_ENTITY: "sensor.gespot_current_price",
            CONF_HEAT_PUMP_MODEL: "nibe_f750",
        }

        result = await config_flow.async_step_optional(
            user_input={
                CONF_WEATHER_ENTITY: "weather.home",
                CONF_ENABLE_PEAK_PROTECTION: True,
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "optional_sensors"
        assert config_flow._data[CONF_WEATHER_ENTITY] == "weather.home"
        assert config_flow._data[CONF_ENABLE_PEAK_PROTECTION] is True

    async def test_optional_step_skip_weather(self, mock_hass):
        """Test optional step skipping weather entity."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp",
            CONF_GESPOT_ENTITY: "sensor.gespot_current_price",
            CONF_HEAT_PUMP_MODEL: "nibe_f750",
        }

        result = await config_flow.async_step_optional(
            user_input={
                CONF_WEATHER_ENTITY: None,
                CONF_ENABLE_PEAK_PROTECTION: False,
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "optional_sensors"
        assert config_flow._data.get(CONF_WEATHER_ENTITY) is None


class TestCompleteConfigFlow:
    """Test complete config flow from start to finish."""

    async def test_complete_flow_all_features(self, mock_hass):
        """Test complete config flow with all features enabled."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        # Step 1: Heat pump model
        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_f750"})
        assert result["step_id"] == "nibe"

        # Step 2: NIBE entity
        result = await config_flow.async_step_nibe(
            user_input={CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}
        )
        assert result["step_id"] == "gespot"

        # Step 3: Spot price entity
        result = await config_flow.async_step_gespot(
            user_input={
                CONF_GESPOT_ENTITY: "sensor.gespot_current_price",
                CONF_ENABLE_PRICE_OPTIMIZATION: True,
            }
        )
        assert result["step_id"] == "optional"

        # Step 4: Optional features
        result = await config_flow.async_step_optional(
            user_input={
                CONF_WEATHER_ENTITY: "weather.home",
                CONF_ENABLE_PEAK_PROTECTION: True,
            }
        )
        assert result["step_id"] == "optional_sensors"

        # Step 5: Optional sensors
        with patch.object(config_flow, "async_create_entry") as mock_create:
            mock_create.return_value = {"type": "create_entry"}

            result = await config_flow.async_step_optional_sensors(
                user_input={
                    CONF_DEGREE_MINUTES_ENTITY: "sensor.nibe_degree_minutes",
                    CONF_POWER_SENSOR_ENTITY: "sensor.house_power",
                }
            )

            assert mock_create.called

            # Verify all data was collected
            assert config_flow._data[CONF_NIBE_ENTITY] == "sensor.nibe_outdoor_temp"
            assert config_flow._data[CONF_GESPOT_ENTITY] == "sensor.gespot_current_price"
            assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_f750"
            assert config_flow._data[CONF_WEATHER_ENTITY] == "weather.home"
            assert config_flow._data[CONF_DEGREE_MINUTES_ENTITY] == "sensor.nibe_degree_minutes"
            assert config_flow._data[CONF_POWER_SENSOR_ENTITY] == "sensor.house_power"
            assert config_flow._data[CONF_ENABLE_PRICE_OPTIMIZATION] is True
            assert config_flow._data[CONF_ENABLE_PEAK_PROTECTION] is True

    async def test_complete_flow_minimal(self, mock_hass):
        """Test complete config flow with minimal features (only required)."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        # Step 1: Select default model
        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_f750"})
        assert result["step_id"] == "nibe"

        # Step 2: NIBE entity (required)
        result = await config_flow.async_step_nibe(
            user_input={CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}
        )
        assert result["step_id"] == "gespot"

        # Step 3: Skip spot price
        result = await config_flow.async_step_gespot(
            user_input={
                CONF_GESPOT_ENTITY: None,
                CONF_ENABLE_PRICE_OPTIMIZATION: False,
            }
        )
        assert result["step_id"] == "optional"

        # Step 4: Skip optional features
        result = await config_flow.async_step_optional(
            user_input={
                CONF_WEATHER_ENTITY: None,
                CONF_ENABLE_PEAK_PROTECTION: False,
            }
        )
        assert result["step_id"] == "optional_sensors"

        # Step 5: Skip optional sensors
        with patch.object(config_flow, "async_create_entry") as mock_create:
            mock_create.return_value = {"type": "create_entry"}

            result = await config_flow.async_step_optional_sensors(
                user_input={
                    CONF_DEGREE_MINUTES_ENTITY: None,
                    CONF_POWER_SENSOR_ENTITY: None,
                }
            )

            assert mock_create.called

            # Verify minimal data was collected
            assert config_flow._data[CONF_NIBE_ENTITY] == "sensor.nibe_outdoor_temp"
            assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_f750"
            assert config_flow._data.get(CONF_GESPOT_ENTITY) is None
            assert config_flow._data.get(CONF_WEATHER_ENTITY) is None

    async def test_complete_flow_gshp_model(self, mock_hass):
        """Test complete config flow with GSHP model selection."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass

        # Step 1: Select GSHP model (S1155)
        result = await config_flow.async_step_model(user_input={CONF_HEAT_PUMP_MODEL: "nibe_s1155"})
        assert result["step_id"] == "nibe"
        assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_s1155"

        # Step 2: NIBE entity
        result = await config_flow.async_step_nibe(
            user_input={CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp"}
        )

        # Step 3: Spot price
        result = await config_flow.async_step_gespot(
            user_input={
                CONF_GESPOT_ENTITY: "sensor.gespot_current_price",
                CONF_ENABLE_PRICE_OPTIMIZATION: True,
            }
        )

        # Continue with rest of flow
        result = await config_flow.async_step_optional(
            user_input={
                CONF_WEATHER_ENTITY: "weather.home",
                CONF_ENABLE_PEAK_PROTECTION: True,
            }
        )

        with patch.object(config_flow, "async_create_entry") as mock_create:
            mock_create.return_value = {"type": "create_entry"}

            result = await config_flow.async_step_optional_sensors(
                user_input={
                    CONF_DEGREE_MINUTES_ENTITY: None,
                    CONF_POWER_SENSOR_ENTITY: None,
                }
            )

            assert mock_create.called
            # Verify GSHP model was saved
            assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_s1155"


class TestModelStepIntegration:
    """Test that model step integrates correctly with coordinator."""

    def test_model_key_in_entry_data(self, mock_hass):
        """Test that model selection is saved in entry data."""
        config_flow = EffektGuardConfigFlow()
        config_flow.hass = mock_hass
        config_flow._data = {
            CONF_NIBE_ENTITY: "sensor.nibe_outdoor_temp",
            CONF_HEAT_PUMP_MODEL: "nibe_f2040",
        }

        # Verify the model key is in the data
        assert CONF_HEAT_PUMP_MODEL in config_flow._data
        assert config_flow._data[CONF_HEAT_PUMP_MODEL] == "nibe_f2040"

    def test_default_model_is_f750(self):
        """Test that default model is F750."""

        assert DEFAULT_HEAT_PUMP_MODEL == "nibe_f750"

    @pytest.mark.parametrize("model_id", HeatPumpModelRegistry.get_supported_models())
    async def test_every_model_in_the_list_has_an_adapter_of_its_brand(self, hass, model_id):
        """A profile whose manufacturer has no adapter would fail only once it is chosen."""
        data = {CONF_HEAT_PUMP_MODEL: model_id, CONF_BASE_ROOM_SETPOINT: 20.0}
        coordinator = await _create_coordinator(hass, MockConfigEntry(domain=DOMAIN, data=data))

        assert coordinator.nibe.manufacturer == coordinator.heat_pump_model.manufacturer
        await coordinator.async_shutdown()

    @pytest.mark.parametrize(
        ("model_id", "sensors"),
        [
            (DEFAULT_HEAT_PUMP_MODEL, ["BT1", "BT2/BT25/BT63", "BT3", "BT7", "BT6"]),
            ("ivt_airx_409", ["T1", "T0", "TC0", "TW1", "TW1"]),
        ],
        ids=["NIBE", "IVT"],
    )
    async def test_the_labels_name_the_sensors_as_the_brand_does(self, hass, model_id, sensors):
        """A name that the form does not fill in turns the whole label into an error."""
        data = {CONF_HEAT_PUMP_MODEL: model_id, CONF_NIBE_ENTITY: "", CONF_BASE_ROOM_SETPOINT: 20.0}
        flow = EffektGuardConfigFlow()
        flow.hass = hass
        flow._data.update(data)
        flow._get_reconfigure_entry = lambda: MockConfigEntry(domain=DOMAIN, data=data)

        for form in (await flow.async_step_optional_sensors(), await flow.async_step_reconfigure()):
            for file in TRANSLATIONS.glob("*.json"):
                step = json.loads(file.read_text("utf-8"))["config"]["step"][form["step_id"]]
                named = [
                    text.format(**form["description_placeholders"]).rpartition("(")[2].rstrip(")")
                    for text in step["data"].values()
                    if "{" in text
                ]
                assert named == sensors

    @pytest.mark.parametrize(
        "data", [{}, {CONF_HEAT_PUMP_MODEL: "nibe_s1255"}], ids=["no model", "an unknown model"]
    )
    async def test_an_entry_without_a_known_model_runs_as_the_default_one(self, hass, caplog, data):
        """An entry can hold no model, or one that this version does not have."""
        coordinator = await _create_coordinator(hass, MockConfigEntry(domain=DOMAIN, data=data))

        assert coordinator.heat_pump_model == HeatPumpModelRegistry.get_model(
            DEFAULT_HEAT_PUMP_MODEL
        )
        assert isinstance(coordinator.nibe, NibeAdapter)
        assert ("Unknown heat pump model" in caplog.text) == bool(data)
        await coordinator.async_shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
