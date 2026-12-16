"""Climate entity for EffektGuard.

Main user interface for the integration. Displays optimization status
and allows manual control.
"""

import logging
from typing import Any

from homeassistant.components.climate import ClimateEntity
from homeassistant.components.climate.const import (
    ClimateEntityFeature,
    HVACMode,
    PRESET_AWAY,
    PRESET_COMFORT,
    PRESET_ECO,
    PRESET_NONE,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_TEMPERATURE, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import (
    CONF_AWAY,
    CONF_ENABLE_OPTIMIZATION,
    CONF_OPTIMIZATION_MODE,
    CONF_TARGET_INDOOR_TEMP,
    DEFAULT_INDOOR_TEMP,
    DOMAIN,
    MAX_INDOOR_TEMP,
    OPTIMIZATION_MODE_BALANCED,
    OPTIMIZATION_MODE_COMFORT,
    OPTIMIZATION_MODE_SAVINGS,
    TEMP_STEP,
)
from .coordinator import EffektGuardCoordinator
from .utils.safety_floor import lowest_target_for, safety_floor_of_entry

_LOGGER = logging.getLogger(__name__)

# This entity DRIVES THE HEAT PUMP: async_set_hvac_mode -> set_optimization_enabled() ->
# async_refresh_and_apply() -> _drive_the_pump(). HA defaults a coordinator-based platform to 0
# (unlimited concurrent calls); 1 serialises them. The control lock in _drive_the_pump already
# serialises the write, so this is belt-and-braces and flags that this entity touches hardware.
PARALLEL_UPDATES = 1


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up EffektGuard climate entity from a config entry."""
    coordinator: EffektGuardCoordinator = hass.data[DOMAIN][entry.entry_id]

    async_add_entities([EffektGuardClimate(coordinator, entry)])


# No RestoreEntity: the mode lives in the config entry, which survives restart on its own and is
# what the coordinator reads. Restoring the entity's own last state just shadowed that source.
class EffektGuardClimate(CoordinatorEntity[EffektGuardCoordinator], ClimateEntity):
    """Climate entity for EffektGuard.

    Main user interface displaying current optimization status and allowing
    manual control of target temperature and optimization mode via presets.
    """

    coordinator: EffektGuardCoordinator
    _attr_has_entity_name = True
    _attr_name = None
    # The native_ names exist from Home Assistant 2026.11.0, the minimum hacs.json declares.
    _attr_native_temperature_unit = UnitOfTemperature.CELSIUS
    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.OFF]
    _attr_preset_modes = [PRESET_NONE, PRESET_ECO, PRESET_AWAY, PRESET_COMFORT]
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE | ClimateEntityFeature.PRESET_MODE
    )
    _attr_max_temp = MAX_INDOOR_TEMP
    _attr_target_temperature_step = TEMP_STEP

    def __init__(
        self,
        coordinator: EffektGuardCoordinator,
        entry: ConfigEntry,
    ):
        """Initialize climate entity."""
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_climate"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="EffektGuard",
            manufacturer="EffektGuard",
            model="Heat Pump Optimizer",
        )
        self._entry = entry
        self._attr_preset_mode = PRESET_NONE

    @property
    def min_temp(self) -> float:
        """The lowest target: one tolerance above the safety floor set in the options.

        The settable minimum must not sit below the safety floor. A settable 15 C with the floor at
        18 C put the setpoint three degrees under it, so the comfort layer cut the offset to
        MIN_OFFSET above the floor while the safety layer boosted MAX_OFFSET below it - a limit
        cycle on a real compressor. Read from the entry each time, so a changed floor applies here
        without a reload. See tests/unit/test_you_cannot_ask_for_a_temperature_the_system_will_fight.py.
        """
        return lowest_target_for(safety_floor_of_entry(self._entry))

    @property
    def hvac_mode(self) -> HVACMode:
        """HEAT when the optimiser is running, OFF when it is not - a VIEW of the config entry.

        The master gate is entry.data["enable_optimization"], which the switch entity writes too.
        Storing hvac_mode privately instead let the thermostat keep displaying OFF while the
        optimiser resumed at the next tick, so both entities read the gate directly now.

        tests/unit/test_the_thermostat_off_switch_actually_turns_it_off.py
        """
        enabled = self._entry.data.get(CONF_ENABLE_OPTIMIZATION, True)
        return HVACMode.HEAT if enabled else HVACMode.OFF

    @property
    def native_current_temperature(self) -> float | None:
        """Return current indoor temperature from NIBE."""
        if self.coordinator.data and "nibe" in self.coordinator.data:
            nibe_state = self.coordinator.data["nibe"]
            if nibe_state and hasattr(nibe_state, "indoor_temp"):
                return nibe_state.indoor_temp
        return None

    @property
    def native_target_temperature(self) -> float | None:
        """Return the target from the config options, held as the engine holds it: above the floor."""
        # Check options first (preferred), fall back to data for migration
        stored = self._entry.options.get(
            CONF_TARGET_INDOOR_TEMP,
            self._entry.data.get(CONF_TARGET_INDOOR_TEMP, DEFAULT_INDOOR_TEMP),
        )
        return max(float(stored), self.min_temp)

    @property
    def preset_mode(self) -> str:
        """Return current preset mode."""
        # Check options first (preferred), fall back to data for migration
        optimization_mode = self._entry.options.get(
            CONF_OPTIMIZATION_MODE,
            self._entry.data.get(CONF_OPTIMIZATION_MODE, OPTIMIZATION_MODE_BALANCED),
        )
        if self._entry.options.get(CONF_AWAY):
            return PRESET_AWAY
        # Map optimization mode to preset
        preset_map = {
            OPTIMIZATION_MODE_COMFORT: PRESET_COMFORT,
            OPTIMIZATION_MODE_BALANCED: PRESET_NONE,
            OPTIMIZATION_MODE_SAVINGS: PRESET_ECO,
        }
        return preset_map.get(optimization_mode, PRESET_NONE)

    async def async_set_temperature(self, **kwargs: Any) -> None:
        """Set target temperature.

        Updates the target temperature in config entry options.
        Optimization engine will use new target in next update cycle.
        """
        if (temperature := kwargs.get(ATTR_TEMPERATURE)) is None:
            return

        temperature = max(self.min_temp, min(temperature, self._attr_max_temp))

        _LOGGER.info("Setting target temperature to %.1f°C", temperature)

        # Update config entry options (triggers update listener)
        # This follows Home Assistant best practices for ClimateEntity
        new_options = dict(self._entry.options)
        new_options[CONF_TARGET_INDOOR_TEMP] = temperature

        # Update the config entry - this automatically triggers the update listener
        # which calls async_update_config() on the coordinator
        self.hass.config_entries.async_update_entry(self._entry, options=new_options)

        # Update this entity's state to show new target temperature immediately
        # This is safe because we're only updating the climate entity's own state,
        # not triggering a coordinator data refresh that would affect other entities
        self.async_write_ha_state()

    async def async_set_hvac_mode(self, hvac_mode: HVACMode | str) -> None:
        """Set HVAC mode.

        HEAT: Optimization active
        OFF: Optimization disabled. The offset is held at 0 (an external change is written back
             to 0) and no decision layer runs, safety included - the pump's own curve is in charge.
        """
        # Convert string to HVACMode if needed
        if isinstance(hvac_mode, str):
            hvac_mode = HVACMode(hvac_mode)

        _LOGGER.info("Setting HVAC mode to %s", hvac_mode)
        enabled = hvac_mode != HVACMode.OFF

        # The coordinator changes the persisted gate only after the hardware transition succeeds,
        # so the entity cannot display OFF while NIBE still holds a non-neutral offset.
        await self.coordinator.set_optimization_enabled(enabled)

        self.async_write_ha_state()

    async def async_set_preset_mode(self, preset_mode: str) -> None:
        """Set preset mode.

        Maps preset to optimization mode:
        - COMFORT: Minimize temperature deviation, accept higher costs
        - NONE/BALANCED: Balance comfort and savings
        - ECO: Maximize savings, wider temperature tolerance
        - AWAY: ECO, holding AWAY_SETBACK below the target
        """
        _LOGGER.info("Setting preset mode to %s", preset_mode)

        # Map preset to optimization mode
        mode_map = {
            PRESET_COMFORT: OPTIMIZATION_MODE_COMFORT,
            PRESET_NONE: OPTIMIZATION_MODE_BALANCED,
            PRESET_ECO: OPTIMIZATION_MODE_SAVINGS,
            PRESET_AWAY: OPTIMIZATION_MODE_SAVINGS,
        }

        optimization_mode = mode_map.get(preset_mode, OPTIMIZATION_MODE_BALANCED)

        # Update config entry options (triggers update listener)
        # This follows Home Assistant best practices for ClimateEntity preset changes
        new_options = dict(self._entry.options)
        new_options[CONF_OPTIMIZATION_MODE] = optimization_mode
        new_options[CONF_AWAY] = preset_mode == PRESET_AWAY

        self.hass.config_entries.async_update_entry(self._entry, options=new_options)
        # This automatically calls async_reload_entry() which updates coordinator config
        # via async_update_config() - no need for explicit refresh

    # Sync method stubs required by ClimateEntity abstract base class.
    # These delegate to async versions - Home Assistant handles the async call.
    def set_temperature(self, **kwargs: Any) -> None:
        """Set new target temperature (sync wrapper)."""
        raise NotImplementedError("Use async_set_temperature")

    def set_hvac_mode(self, hvac_mode: HVACMode) -> None:
        """Set new target hvac mode (sync wrapper)."""
        raise NotImplementedError("Use async_set_hvac_mode")

    def set_preset_mode(self, preset_mode: str) -> None:
        """Set new preset mode (sync wrapper)."""
        raise NotImplementedError("Use async_set_preset_mode")

    def turn_on(self) -> None:
        """Turn the entity on (not used - use set_hvac_mode)."""
        raise NotImplementedError("Use async_set_hvac_mode with HVACMode.HEAT")

    def turn_off(self) -> None:
        """Turn the entity off (not used - use set_hvac_mode)."""
        raise NotImplementedError("Use async_set_hvac_mode with HVACMode.OFF")

    def toggle(self) -> None:
        """Toggle the entity (not supported)."""
        raise NotImplementedError("Toggle not supported")

    def set_humidity(self, humidity: int) -> None:
        """Set new target humidity (not supported)."""
        raise NotImplementedError("Humidity control not supported")

    def set_fan_mode(self, fan_mode: str) -> None:
        """Set new target fan mode (not supported)."""
        raise NotImplementedError("Fan mode not supported")

    def set_swing_mode(self, swing_mode: str) -> None:
        """Set new target swing mode (not supported)."""
        raise NotImplementedError("Swing mode not supported")

    def set_swing_horizontal_mode(self, swing_horizontal_mode: str) -> None:
        """Set new target horizontal swing mode (not supported)."""
        raise NotImplementedError("Horizontal swing mode not supported")

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return additional state attributes."""
        attrs = {}

        if self.coordinator.data:
            # None until the pump first answers: the coordinator's startup data carries no decision,
            # and Home Assistant adds this entity on that data.
            if decision := self.coordinator.data.get("decision"):
                attrs["current_offset"] = self.coordinator.current_offset
                attrs["optimization_reasoning"] = decision.reasoning

            # NIBE state
            if "nibe" in self.coordinator.data:
                nibe_state = self.coordinator.data["nibe"]
                if nibe_state:
                    attrs["outdoor_temp"] = getattr(nibe_state, "outdoor_temp", None)
                    attrs["supply_temp"] = getattr(nibe_state, "supply_temp", None)
                    attrs["degree_minutes"] = getattr(nibe_state, "degree_minutes", None)

            # Price info
            if "price" in self.coordinator.data:
                price_data = self.coordinator.data["price"]
                if price_data and hasattr(price_data, "current_price"):
                    attrs["current_price"] = price_data.current_price

            # Peak tracking
            attrs["monthly_peak"] = self.coordinator.current_peak

        return attrs
