"""Config flow for EffektGuard integration."""

import logging
from typing import Any

import voluptuous as vol

from homeassistant import config_entries
from homeassistant.config_entries import ConfigFlowResult
from homeassistant.const import STATE_UNAVAILABLE, UnitOfTemperature
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er, selector

from .options import EffektGuardOptionsFlow
from .adapters import PUMP_ADAPTERS
from .adapters.ivt_adapter import IvtAdapter, ivt_entities, missing_entities, room_settings
from .const import (
    CONF_ADDITIONAL_INDOOR_SENSORS,
    CONF_BASE_ROOM_SETPOINT,
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_ENABLE_PEAK_PROTECTION,
    CONF_ENABLE_PRICE_OPTIMIZATION,
    CONF_GESPOT_ENTITY,
    CONF_HEAT_PUMP_MODEL,
    CONF_INDOOR_TEMP_METHOD,
    CONF_NIBE_ENTITY,
    CONF_NIBE_TEMP_LUX_ENTITY,
    CONF_POWER_SENSOR_ENTITY,
    CONF_WEATHER_ENTITY,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    DEFAULT_HEAT_PUMP_MODEL,
    DEFAULT_INDOOR_TEMP_METHOD,
    DOMAIN,
    INDOOR_TEMP_METHODS,
    IVT_MODE_MANUAL,
    IVT_ROOM_SETTING_MAX,
    IVT_ROOM_SETTING_MIN,
    IVT_ROOM_SETTING_STEP,
    NIBE_DISCOVERY_PATTERNS,
    PUMP_MANUAL_OVERRIDE_KEYS,
)
from .models import HeatPumpModelRegistry

_LOGGER = logging.getLogger(__name__)

# Entity fields users may set, clear, or leave on auto-discovery.
# Selectors allow sensor/number/input_number because local NIBE sources
# (nibe_heatpump, MyUplink) expose writable values as NUMBER entities and
# generic Modbus setups wrap registers in template numbers (issue #18).
SOURCE_ENTITY_DOMAINS = ["sensor", "number", "input_number"]

# Manual override fields shown in optional_sensors and reconfigure
# (single source of truth: the adapter's override map in const.py)
MANUAL_SENSOR_OVERRIDE_FIELDS: tuple[str, ...] = tuple(PUMP_MANUAL_OVERRIDE_KEYS.values())


def _optional_entity_field(
    schema_dict: dict[Any, Any],
    conf_key: str,
    entity_selector: selector.EntitySelector,
    suggested: str | list[str] | None,
) -> None:
    """Add an optional entity selector that can be cleared by the user.

    Uses suggested_value instead of default: a voluptuous default is re-applied
    when the field is emptied, which makes stored entities impossible to clear.
    """
    if suggested:
        key = vol.Optional(conf_key, description={"suggested_value": suggested})
    else:
        key = vol.Optional(conf_key)
    schema_dict[key] = entity_selector


def _manual_override_schema(schema_dict: dict[Any, Any], current: dict[str, Any]) -> None:
    """Add the manual sensor-override fields to a schema dict.

    Overrides beat name-pattern discovery in the adapter. Domain filtering is
    deliberately loose (no device_class requirement): Modbus setups often lack
    device_class metadata, and these fields exist precisely for such setups.
    """
    for conf_key in MANUAL_SENSOR_OVERRIDE_FIELDS:
        _optional_entity_field(
            schema_dict,
            conf_key,
            selector.EntitySelector(selector.EntitySelectorConfig(domain=SOURCE_ENTITY_DOMAINS)),
            current.get(conf_key),
        )


def _ivt_schema(settings: dict[str, float], current: dict[str, Any]) -> dict[Any, Any]:
    """An IVT's control and its base setting - asked at setup and in Reconfigure."""
    return {
        vol.Required(CONF_NIBE_ENTITY, default=current[CONF_NIBE_ENTITY]): selector.EntitySelector(
            selector.EntitySelectorConfig(domain="number", include_entities=list(settings))
        ),
        vol.Required(
            CONF_BASE_ROOM_SETPOINT, default=current[CONF_BASE_ROOM_SETPOINT]
        ): selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=IVT_ROOM_SETTING_MIN,
                max=IVT_ROOM_SETTING_MAX,
                step=IVT_ROOM_SETTING_STEP,
                unit_of_measurement=UnitOfTemperature.CELSIUS,
                mode=selector.NumberSelectorMode.BOX,
            )
        ),
    }


def _ivt_refusal(hass: HomeAssistant, room_setting: str) -> tuple[str, dict[str, str]] | None:
    """Why EffektGuard cannot control an IVT by this room setting now: the error, what it names."""
    entities = ivt_entities(hass, room_setting)
    if missing := missing_entities(entities):
        return "ivt_entities_missing", {"entities": ", ".join(missing)}
    mode_entity = entities["operating_mode"].entity_id
    mode = hass.states.get(mode_entity)
    if mode is None or mode.state != IVT_MODE_MANUAL:
        now = mode.state if mode else STATE_UNAVAILABLE
        return "ivt_not_manual", {"mode_entity": mode_entity, "mode": now}
    return None


def _indoor_temp_method_selector() -> selector.SelectSelector:
    """How the room sensors combine - offered at setup and in Reconfigure."""
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=list(INDOOR_TEMP_METHODS),
            mode=selector.SelectSelectorMode.DROPDOWN,
            translation_key=CONF_INDOOR_TEMP_METHOD,
        )
    )


class EffektGuardConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle a config flow for EffektGuard."""

    VERSION = CONFIG_ENTRY_VERSION
    MINOR_VERSION = CONFIG_ENTRY_MINOR_VERSION

    def __init__(self) -> None:
        """Initialize config flow."""
        self._data: dict[str, Any] = {}

    def is_matching(self, other_flow: "EffektGuardConfigFlow") -> bool:
        """Return True if this flow matches another flow in progress."""
        # Only one EffektGuard instance is supported
        return True

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Handle the initial step - the heat pump model, which decides the pump's adapter."""
        return await self.async_step_model()

    async def async_step_nibe(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Handle NIBE integration selection."""
        errors = {}

        if user_input is not None:
            # Store NIBE entity
            self._data[CONF_NIBE_ENTITY] = user_input[CONF_NIBE_ENTITY]

            # Validate NIBE entity exists
            nibe_entity = user_input[CONF_NIBE_ENTITY]
            if not self.hass.states.get(nibe_entity):
                errors["base"] = "nibe_entity_not_found"
            else:
                return await self.async_step_gespot()

        # Discover NIBE entities (but don't abort if none found - entities may still load)
        nibe_entities = self._discover_nibe_entities()

        # Build helpful description based on discovery results
        if nibe_entities:
            info_msg = f"Found {len(nibe_entities)} NIBE offset entity(ies). Select the heating curve offset control."
        else:
            info_msg = (
                "No NIBE offset entities auto-detected. "
                "If your NIBE integration (MyUplink, nibe_heatpump, Modbus) just "
                "loaded, wait a moment and try again. Otherwise, manually select "
                "the number entity that controls the heating curve offset "
                "(register 47011 on F-series)."
            )

        return self.async_show_form(
            step_id="nibe",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_NIBE_ENTITY): selector.EntitySelector(
                        selector.EntitySelectorConfig(
                            domain=["number"],
                            multiple=False,
                        )
                    ),
                }
            ),
            errors=errors,
            description_placeholders={
                "nibe_count": str(len(nibe_entities)),
                "info": info_msg,
            },
        )

    async def async_step_ivt(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Handle an IVT's room setting, its control instead of a curve offset."""
        errors = {}
        placeholders = {}
        settings = room_settings(self.hass)
        if not settings:
            return self.async_abort(reason="ivt_not_found")

        if user_input is not None:
            refusal = _ivt_refusal(self.hass, user_input[CONF_NIBE_ENTITY])
            if refusal is None:
                self._data.update(user_input)
                return await self.async_step_gespot()
            errors["base"], placeholders = refusal

        room_setting, base = next(iter(settings.items()))
        first = {CONF_NIBE_ENTITY: room_setting, CONF_BASE_ROOM_SETPOINT: base}

        return self.async_show_form(
            step_id="ivt",
            data_schema=vol.Schema(_ivt_schema(settings, user_input or first)),
            errors=errors,
            description_placeholders=placeholders,
        )

    async def async_step_gespot(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Configure spot price integration."""
        errors = {}

        if user_input is not None:
            # Store spot price settings
            self._data[CONF_GESPOT_ENTITY] = user_input.get(CONF_GESPOT_ENTITY)
            self._data[CONF_ENABLE_PRICE_OPTIMIZATION] = user_input.get(
                CONF_ENABLE_PRICE_OPTIMIZATION, True
            )

            # Validate if provided
            if self._data[CONF_GESPOT_ENTITY]:
                gespot_entity = self._data[CONF_GESPOT_ENTITY]
                if not self.hass.states.get(gespot_entity):
                    errors["base"] = "gespot_entity_not_found"
                else:
                    return await self.async_step_optional()
            else:
                return await self.async_step_optional()

        # Auto-detect spot price entities (prioritizes current_price sensors)
        gespot_entities = self._discover_gespot_entities()
        auto_detected_gespot = gespot_entities[0] if gespot_entities else None

        schema_dict: dict[Any, Any] = {}

        _optional_entity_field(
            schema_dict,
            CONF_GESPOT_ENTITY,
            selector.EntitySelector(selector.EntitySelectorConfig(domain="sensor")),
            auto_detected_gespot,
        )

        schema_dict[vol.Optional(CONF_ENABLE_PRICE_OPTIMIZATION, default=True)] = (
            selector.BooleanSelector()
        )

        # Create description message
        if gespot_entities:
            detection_msg = f"Auto-detected {len(gespot_entities)} spot price sensor(s)"
            if auto_detected_gespot:
                detection_msg += f". Selected: {auto_detected_gespot.split('.')[-1]}"
        else:
            detection_msg = (
                "No spot price sensors detected. Please configure a spot price integration first."
            )

        return self.async_show_form(
            step_id="gespot",
            data_schema=vol.Schema(schema_dict),
            errors=errors,
            description_placeholders={
                "gespot_count": str(len(gespot_entities)),
                "detection_info": detection_msg,
            },
        )

    async def async_step_model(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Handle heat pump model selection."""
        errors = {}

        if user_input is not None:
            model = user_input[CONF_HEAT_PUMP_MODEL]
            self._data[CONF_HEAT_PUMP_MODEL] = model
            if HeatPumpModelRegistry.get_model(model).manufacturer == IvtAdapter.manufacturer:
                return await self.async_step_ivt()
            return await self.async_step_nibe()

        return self.async_show_form(
            step_id="model",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_HEAT_PUMP_MODEL,
                        default=DEFAULT_HEAT_PUMP_MODEL,
                    ): vol.In(HeatPumpModelRegistry.get_model_labels()),
                }
            ),
            errors=errors,
            description_placeholders={
                "model_info": "Select your heat pump model for optimized control"
            },
        )

    async def async_step_optional(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Configure optional features."""
        if user_input is not None:
            # Store optional settings
            self._data[CONF_WEATHER_ENTITY] = user_input.get(CONF_WEATHER_ENTITY)
            self._data[CONF_ENABLE_PEAK_PROTECTION] = user_input.get(
                CONF_ENABLE_PEAK_PROTECTION, True
            )

            # Move to optional sensors step
            return await self.async_step_optional_sensors()

        # Discover weather entities
        weather_entities = self._discover_weather_entities()

        return self.async_show_form(
            step_id="optional",
            data_schema=vol.Schema(
                {
                    vol.Optional(CONF_WEATHER_ENTITY): selector.EntitySelector(
                        selector.EntitySelectorConfig(
                            domain="weather",
                        )
                    ),
                    vol.Optional(
                        CONF_ENABLE_PEAK_PROTECTION, default=True
                    ): selector.BooleanSelector(),
                }
            ),
            description_placeholders={"weather_count": str(len(weather_entities))},
        )

    async def async_step_optional_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Configure optional sensors (degree minutes, power meter, extra temp sensors)."""
        if user_input is not None:
            # Store optional sensor settings
            self._data[CONF_DEGREE_MINUTES_ENTITY] = user_input.get(CONF_DEGREE_MINUTES_ENTITY)
            self._data[CONF_POWER_SENSOR_ENTITY] = user_input.get(CONF_POWER_SENSOR_ENTITY)
            self._data[CONF_NIBE_TEMP_LUX_ENTITY] = user_input.get(CONF_NIBE_TEMP_LUX_ENTITY)
            self._data[CONF_ADDITIONAL_INDOOR_SENSORS] = user_input.get(
                CONF_ADDITIONAL_INDOOR_SENSORS, []
            )
            self._data[CONF_INDOOR_TEMP_METHOD] = user_input.get(
                CONF_INDOOR_TEMP_METHOD, DEFAULT_INDOOR_TEMP_METHOD
            )
            for conf_key in MANUAL_SENSOR_OVERRIDE_FIELDS:
                self._data[conf_key] = user_input.get(conf_key)

            # Create entry
            return self.async_create_entry(
                title="EffektGuard",
                data=self._data,
            )

        # Auto-detect degree minutes sensor
        dm_entities = self._discover_degree_minutes_entities()
        auto_detected_dm = dm_entities[0] if dm_entities else None

        # Auto-detect temporary lux switch (DHW control)
        temp_lux_entities = self._discover_temp_lux_entities()
        auto_detected_temp_lux = temp_lux_entities[0] if temp_lux_entities else None

        schema_dict: dict[Any, Any] = {}

        # Degree minutes (optional) - a NUMBER entity on nibe_heatpump/MyUplink
        # (writable register), a sensor on generic Modbus setups (issue #18)
        _optional_entity_field(
            schema_dict,
            CONF_DEGREE_MINUTES_ENTITY,
            selector.EntitySelector(selector.EntitySelectorConfig(domain=SOURCE_ENTITY_DOMAINS)),
            auto_detected_dm,
        )

        # Power meter sensor (optional). Never suggested: a sensor does not say whether it measures the
        # house or one appliance, and peak protection follows it.
        _optional_entity_field(
            schema_dict,
            CONF_POWER_SENSOR_ENTITY,
            selector.EntitySelector(
                selector.EntitySelectorConfig(
                    domain="sensor",
                    device_class="power",
                )
            ),
            None,
        )

        # Temporary lux switch (DHW control, optional)
        _optional_entity_field(
            schema_dict,
            CONF_NIBE_TEMP_LUX_ENTITY,
            selector.EntitySelector(
                selector.EntitySelectorConfig(domain=["switch", "input_boolean", "number"])
            ),
            auto_detected_temp_lux,
        )

        # Additional indoor temperature sensors (optional, multi-select)
        schema_dict[vol.Optional(CONF_ADDITIONAL_INDOOR_SENSORS)] = selector.EntitySelector(
            selector.EntitySelectorConfig(
                domain="sensor",
                device_class="temperature",
                multiple=True,
            )
        )

        # Manual overrides for core NIBE sensors - required when name-pattern
        # discovery cannot find them (generic Modbus, renamed entities)
        _manual_override_schema(schema_dict, self._data)

        # Indoor temperature calculation method
        schema_dict[vol.Optional(CONF_INDOOR_TEMP_METHOD, default=DEFAULT_INDOOR_TEMP_METHOD)] = (
            _indoor_temp_method_selector()
        )

        model = HeatPumpModelRegistry.get_model_or_default(self._data.get(CONF_HEAT_PUMP_MODEL))
        return self.async_show_form(
            step_id="optional_sensors",
            data_schema=vol.Schema(schema_dict),
            description_placeholders={
                **PUMP_ADAPTERS[model.manufacturer].sensor_names,  # for the override labels
                "dm_detected": "✓ Auto-detected" if auto_detected_dm else "❌ Not found",
                "temp_lux_detected": (
                    "✓ Auto-detected" if auto_detected_temp_lux else "❌ Not found"
                ),
                "power_note": "Power meter enables accurate peak tracking (estimated from heat pump data if not provided)",
                "temp_lux_note": "Temporary lux switch enables intelligent DHW scheduling and thermal debt protection (DHW optimization disabled if not provided)",
            },
        )

    def _discover_nibe_entities(self) -> list[str]:
        """Discover NIBE heating curve offset entities.

        Filters for writable number entities matching the shared offset
        patterns (const.NIBE_DISCOVERY_PATTERNS). Source-neutral: MyUplink,
        nibe_heatpump, and template numbers wrapping Modbus writes all qualify
        (issue #18).
        """
        entities = []
        # Count only NIBE-specific patterns: the bare "offset" pattern would
        # count unrelated calibration numbers (TRV/Tado temperature offsets)
        # and mislead the "Found N" message. The selector itself stays open.
        offset_patterns = [p for p in NIBE_DISCOVERY_PATTERNS["offset"] if p != "offset"]

        for state in self.hass.states.async_all("number"):
            entity_id = state.entity_id
            entity_lower = entity_id.lower()

            # Must be related to NIBE offset/curve control
            if not any(pattern in entity_lower for pattern in offset_patterns):
                continue

            # Exclude entities with translation errors
            friendly_name = state.attributes.get("friendly_name", "")
            if "text not found" in friendly_name.lower():
                continue

            entities.append(entity_id)

        return entities

    def _discover_gespot_entities(self) -> list[str]:
        """Discover spot price entities.

        Auto-detect spot price integration sensors:
        - sensor.gespot_current_price_* (preferred - real-time 15-min prices)
        - sensor.gespot_average_price_*
        - sensor.gespot_peak_price_*
        - sensor.gespot_off_peak_price_*
        - sensor.gespot_next_interval_price_*

        Prioritizes current_price sensor as it's most relevant for optimization.
        """
        entities = []
        current_price_entities = []

        for state in self.hass.states.async_all():
            entity_id = state.entity_id
            entity_lower = entity_id.lower()

            # Match spot price sensors
            if not entity_id.startswith("sensor."):
                continue

            # Check for spot price patterns
            is_gespot = (
                "gespot" in entity_lower
                or entity_id.startswith("sensor.ge_spot")
                or entity_id.startswith("sensor.ge-spot")
            )

            if not is_gespot:
                continue

            # Prioritize current_price sensors (real-time 15-min interval data)
            if "current_price" in entity_lower or "current-price" in entity_lower:
                current_price_entities.append(entity_id)
            else:
                entities.append(entity_id)

        # Return current_price sensors first, then others
        return current_price_entities + entities

    def _discover_weather_entities(self) -> list[str]:
        """Discover weather entities."""
        entities = []
        for state in self.hass.states.async_all():
            if state.entity_id.startswith("weather."):
                entities.append(state.entity_id)
        return entities

    def _discover_degree_minutes_entities(self) -> list[str]:
        """Discover NIBE degree minutes entities.

        Scans sensor AND number domains: nibe_heatpump and MyUplink expose
        degree minutes as a writable NUMBER entity (register 43005/40940),
        generic Modbus setups as a sensor (issue #18).

        Auto-detect common patterns:
        - *gradminuter* (Swedish)
        - *degree_minutes*
        - *_gm_* / *_dm_* (abbreviations, requires NIBE-related entity id)
        """
        entities = []
        search_terms = [
            "gradminuter",
            "degree_minutes",
            "degree_minute",
            "_gm_",
            "_dm_",
        ]

        ent_reg = er.async_get(self.hass)

        for state in self.hass.states.async_all(("sensor", "number")):
            entity_id = state.entity_id
            entity_lower = entity_id.lower()

            # Check for any search term in entity ID
            for term in search_terms:
                if term in entity_lower:
                    # Explicit degree-minutes name is always accepted
                    if "gradminuter" in entity_lower or "degree_minute" in entity_lower:
                        entities.append(entity_id)
                        break
                    # Abbreviations (_gm_/_dm_) need a NIBE source to avoid
                    # false positives. MyUplink ids carry the DEVICE name, not
                    # "myuplink", so check the registry platform, with the
                    # name substring as fallback for renamed entities.
                    entity_entry = ent_reg.async_get(entity_id)
                    if (
                        entity_entry and entity_entry.platform in ("myuplink", "nibe_heatpump")
                    ) or ("nibe" in entity_lower):
                        entities.append(entity_id)
                        break

        # A setting of nibe_heatpump's stands still, such as "smart energy source ... start DM". Its
        # entities keep the title from NIBE's list, where only the degree minutes begin with it ("Limit
        # DM", 40019, in older lists). Where a setting comes first, those of the pump whose offset was
        # picked are suggested instead, or none.
        entries = [ent_reg.async_get(entity_id) for entity_id in entities]
        local = [entry for entry in entries if entry and entry.platform == "nibe_heatpump"]
        readings = [
            entry
            for entry in local
            if str(entry.original_name).lower().startswith(("degree minutes", "limit dm"))
        ]
        if entries and entries[0] in local and entries[0] not in readings:
            offset = ent_reg.async_get(self._data.get(CONF_NIBE_ENTITY, ""))
            return [
                entry.entity_id
                for entry in readings
                if offset and offset.config_entry_id == entry.config_entry_id
            ]

        return entities

    def _discover_temp_lux_entities(self) -> list[str]:
        """Discover NIBE temporary lux switch for DHW control.

        Searches for switch entities with patterns:
        - switch.*temporary*lux*
        - switch.*temp*lux*
        - switch.*50004* (NIBE parameter ID)
        - Related to NIBE/MyUplink integration

        nibe_heatpump gives an S-series no such switch: its boost is the number More hot water,
        register 40698. It is suggested where no lux switch is found and nibe_heatpump made the
        chosen offset entity too, for the same pump. Otherwise the owner selects it.

        An IVT's extra hot water is the switch of the pump whose room setting was picked.
        """
        ivt_boost = ivt_entities(self.hass, self._data.get(CONF_NIBE_ENTITY, "")).get(
            "hot_water_boost"
        )
        if ivt_boost and not ivt_boost.disabled:
            return [ivt_boost.entity_id]

        entities = []
        numbers = []
        ent_reg = er.async_get(self.hass)
        offset = ent_reg.async_get(self._data.get(CONF_NIBE_ENTITY, ""))

        for state in self.hass.states.async_all():
            entity_id = state.entity_id

            # More hot water, by the register in nibe_heatpump's unique id: its name and its
            # entity id are the owner's to change. Only with the offset entity chosen a step back
            # from the same nibe_heatpump pump: any other offset entity does not say whose it is.
            if entity_id.startswith("number."):
                number = ent_reg.async_get(entity_id)
                if (
                    number
                    and number.platform == "nibe_heatpump"
                    and number.unique_id.endswith("-40698")
                    and offset
                    and offset.config_entry_id == number.config_entry_id
                ):
                    numbers.append(entity_id)
                continue

            # Must be a switch entity
            if not entity_id.startswith("switch."):
                continue

            entity_lower = entity_id.lower()

            # Check for temporary lux patterns
            is_temp_lux = (
                ("temporary" in entity_lower and "lux" in entity_lower)
                or ("temp" in entity_lower and "lux" in entity_lower)
                or "50004" in entity_lower  # MyUplink parameter ID
                or "48132" in entity_lower  # F-series Modbus register
            )

            if not is_temp_lux:
                continue

            # Verify it's from a NIBE source integration or NIBE-related by name
            entity_entry = ent_reg.async_get(entity_id)
            if entity_entry and entity_entry.platform in ("myuplink", "nibe_heatpump"):
                entities.append(entity_id)
            elif any(
                term in entity_lower
                for term in [
                    "nibe",
                    "myuplink",
                    "f750",
                    "f470",
                    "f1145",
                    "f1155",
                    "f1245",
                    "f1255",
                    "s1155",
                    "48132",
                ]
            ):
                # Entity ID contains NIBE model numbers, register, or source name
                entities.append(entity_id)

        # A lux switch found stays the suggestion. More hot water is for a pump that has none.
        return entities or numbers

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguration of entity selections.

        Allows users to change entity selections (offset control, price source,
        weather, power sensor, manual sensor overrides, etc.) without recreating
        the entire integration. Fields left empty are cleared (back to
        auto-discovery); the offset entity keeps its previous value when left
        empty because the integration cannot work without one. The model can
        only become another one of the same brand: the control is the brand's.
        """
        errors = {}
        placeholders = {}
        entry = self._get_reconfigure_entry()
        manufacturer = HeatPumpModelRegistry.get_model_or_default(
            entry.data.get(CONF_HEAT_PUMP_MODEL)
        ).manufacturer
        is_ivt = manufacturer == IvtAdapter.manufacturer

        if user_input is not None:
            # Explicit None for absent optional fields so clearing works;
            # async_update_reload_and_abort merges data_updates over entry.data
            data_updates: dict[str, Any] = {
                CONF_GESPOT_ENTITY: user_input.get(CONF_GESPOT_ENTITY),
                CONF_WEATHER_ENTITY: user_input.get(CONF_WEATHER_ENTITY),
                CONF_DEGREE_MINUTES_ENTITY: user_input.get(CONF_DEGREE_MINUTES_ENTITY),
                CONF_POWER_SENSOR_ENTITY: user_input.get(CONF_POWER_SENSOR_ENTITY),
                CONF_NIBE_TEMP_LUX_ENTITY: user_input.get(CONF_NIBE_TEMP_LUX_ENTITY),
                CONF_ADDITIONAL_INDOOR_SENSORS: user_input.get(CONF_ADDITIONAL_INDOOR_SENSORS, []),
                CONF_INDOOR_TEMP_METHOD: user_input.get(
                    CONF_INDOOR_TEMP_METHOD,
                    entry.data.get(CONF_INDOOR_TEMP_METHOD, DEFAULT_INDOOR_TEMP_METHOD),
                ),
            }
            for conf_key in MANUAL_SENSOR_OVERRIDE_FIELDS:
                data_updates[conf_key] = user_input.get(conf_key)

            # Model and offset entity are required - keep old values if empty
            if user_input.get(CONF_HEAT_PUMP_MODEL):
                data_updates[CONF_HEAT_PUMP_MODEL] = user_input[CONF_HEAT_PUMP_MODEL]

            nibe_entity = user_input.get(CONF_NIBE_ENTITY)
            if is_ivt:
                data_updates[CONF_NIBE_ENTITY] = nibe_entity
                data_updates[CONF_BASE_ROOM_SETPOINT] = user_input[CONF_BASE_ROOM_SETPOINT]
                if refusal := _ivt_refusal(self.hass, nibe_entity):
                    errors["base"], placeholders = refusal
            elif nibe_entity:
                if not self.hass.states.get(nibe_entity):
                    errors["base"] = "nibe_entity_not_found"
                else:
                    data_updates[CONF_NIBE_ENTITY] = nibe_entity

            if not errors:
                # A running entry is reloaded by its update listener (async_reload_entry). One whose
                # setup failed has no listener.
                if entry.update_listeners:
                    return self.async_update_and_abort(entry, data_updates=data_updates)
                return self.async_update_reload_and_abort(entry, data_updates=data_updates)

        schema_dict: dict[Any, Any] = {}

        # Model uses default= (not suggested_value): it must never be cleared,
        # an empty submit keeps the stored model
        schema_dict[
            vol.Optional(
                CONF_HEAT_PUMP_MODEL,
                default=entry.data.get(CONF_HEAT_PUMP_MODEL, DEFAULT_HEAT_PUMP_MODEL),
            )
        ] = vol.In(HeatPumpModelRegistry.get_model_labels(manufacturer))
        if is_ivt:
            schema_dict.update(_ivt_schema(room_settings(self.hass), dict(entry.data)))
        else:
            _optional_entity_field(
                schema_dict,
                CONF_NIBE_ENTITY,
                selector.EntitySelector(selector.EntitySelectorConfig(domain=["number"])),
                entry.data.get(CONF_NIBE_ENTITY),
            )
        # A price source installed after setup must be selectable here, not only in the
        # initial flow - otherwise the only remedy is deleting the entry (issue #18)
        _optional_entity_field(
            schema_dict,
            CONF_GESPOT_ENTITY,
            selector.EntitySelector(selector.EntitySelectorConfig(domain="sensor")),
            entry.data.get(CONF_GESPOT_ENTITY),
        )
        _optional_entity_field(
            schema_dict,
            CONF_WEATHER_ENTITY,
            selector.EntitySelector(selector.EntitySelectorConfig(domain="weather")),
            entry.data.get(CONF_WEATHER_ENTITY),
        )
        _optional_entity_field(
            schema_dict,
            CONF_DEGREE_MINUTES_ENTITY,
            selector.EntitySelector(selector.EntitySelectorConfig(domain=SOURCE_ENTITY_DOMAINS)),
            entry.data.get(CONF_DEGREE_MINUTES_ENTITY),
        )
        _optional_entity_field(
            schema_dict,
            CONF_POWER_SENSOR_ENTITY,
            selector.EntitySelector(
                selector.EntitySelectorConfig(
                    domain="sensor",
                    device_class="power",
                )
            ),
            entry.data.get(CONF_POWER_SENSOR_ENTITY),
        )
        _optional_entity_field(
            schema_dict,
            CONF_NIBE_TEMP_LUX_ENTITY,
            selector.EntitySelector(
                selector.EntitySelectorConfig(domain=["switch", "input_boolean", "number"])
            ),
            entry.data.get(CONF_NIBE_TEMP_LUX_ENTITY),
        )
        _optional_entity_field(
            schema_dict,
            CONF_ADDITIONAL_INDOOR_SENSORS,
            selector.EntitySelector(
                selector.EntitySelectorConfig(
                    domain="sensor",
                    device_class="temperature",
                    multiple=True,
                )
            ),
            entry.data.get(CONF_ADDITIONAL_INDOOR_SENSORS, []),
        )
        # default= (not suggested_value), like the model: a method is always set
        schema_dict[
            vol.Optional(
                CONF_INDOOR_TEMP_METHOD,
                default=entry.data.get(CONF_INDOOR_TEMP_METHOD, DEFAULT_INDOOR_TEMP_METHOD),
            )
        ] = _indoor_temp_method_selector()
        _manual_override_schema(schema_dict, dict(entry.data))

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=vol.Schema(schema_dict),
            errors=errors,
            description_placeholders={
                "info": "Change entity selections. Integration will reload automatically.",
                **PUMP_ADAPTERS[manufacturer].sensor_names,  # for the override labels
                **placeholders,
            },
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Create the options flow."""
        return EffektGuardOptionsFlow()
