"""The EffektGuard integration.

EffektGuard is a Home Assistant integration for intelligent NIBE heat pump control,
optimizing for Swedish electricity costs (spot prices and effect tariffs) while
maintaining comfort.

This integration leverages existing integrations (NIBE Myuplink, spot price, weather)
to implement original optimization algorithms designed specifically for Sweden's
effect tariff system.
"""

import logging
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import Platform
from homeassistant.core import HassJob, HomeAssistant, SupportsResponse
from homeassistant.exceptions import (
    HomeAssistantError,
    ServiceValidationError,
)
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .adapters import PUMP_ADAPTERS
from .adapters.base import is_of_another_pump
from .adapters.gespot_adapter import GESpotAdapter
from .adapters.weather_adapter import WeatherAdapter
from .const import (
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_NIBE_ENTITY,
    CONF_TARGET_INDOOR_TEMP,
    ATTR_DURATION,
    ATTR_OFFSET,
    CONF_HEAT_PUMP_MODEL,
    CONF_INDOOR_TEMP_METHOD,
    CONF_NIBE_TEMP_LUX_ENTITY,
    DHW_BOOST_COOLDOWN_MINUTES,
    DHW_BOOST_DEFAULT_DURATION_MINUTES,
    DHW_BOOST_MAX_DURATION_MINUTES,
    DHW_BOOST_MIN_DURATION_MINUTES,
    DOMAIN,
    EFFECT_STORAGE_VERSION,
    HEATING_BOOST_COOLDOWN_MINUTES,
    INDOOR_TEMP_METHOD_INTERQUARTILE_MEAN,
    INDOOR_TEMP_METHOD_MEDIAN,
    INTERQUARTILE_MEAN_MINOR_VERSION,
    LEARNING_STORAGE_VERSION,
    MAX_OFFSET,
    MIN_OFFSET,
    SERVICE_BOOST_DHW,
    SERVICE_BOOST_HEATING,
    SERVICE_CALCULATE_OPTIMAL_SCHEDULE,
    SERVICE_FORCE_OFFSET,
    SERVICE_RATE_LIMIT_MINUTES,
    SERVICE_RESET_PEAK_TRACKING,
    SERVICE_RESET_PRICE_COMPARISON,
    STORAGE_KEY,
    STORAGE_KEY_LEARNING,
)
from .coordinator import EffektGuardCoordinator, held_target_of
from .models import HeatPumpModelRegistry
from .optimization.decision_engine import DecisionEngine
from .optimization.effect_layer import EffectManager
from .optimization.price_layer import PriceAnalyzer
from .optimization.thermal_layer import ThermalModel
from .switch import SWITCHES
from .utils.stored_as import stored_as

_LOGGER = logging.getLogger(__name__)

# Service-call cooldowns at MODULE scope, deliberately. They rate-limit the two services that can
# hurt the machine (boost_heating commands MAX_OFFSET; boost_dhw fires the immersion heater via
# temporary lux). On the coordinator they would die with it, and HA's reload re-creates the
# coordinator - so a user could boost to +10 C, reload to clear the cooldown, and boost again.
# single_config_entry is true, so a module global cannot leak across entries.
# See tests/unit/test_the_boost_cooldown_survives_a_reload.py.
# Stamped in UTC: a cooldown is an elapsed duration, and on the local clock the subtraction is
# wall-clock arithmetic - 50 real minutes after a boost at 02:50 CEST on the night the clocks go
# back it still reported 3300 s of a 45-minute cooldown remaining.
_service_last_called: dict[str, datetime] = {}


def _check_service_cooldown(service_name: str, cooldown_minutes: int) -> tuple[bool, int]:
    """Check if service is in cooldown period.

    Args:
        service_name: Name of the service to check
        cooldown_minutes: Cooldown duration in minutes

    Returns:
        Tuple of (is_allowed, remaining_time_seconds)
        - is_allowed: True if service can be called, False if in cooldown
        - remaining_time_seconds: Seconds remaining in cooldown (0 if allowed)
    """
    service_key = f"{DOMAIN}_{service_name}"
    now = dt_util.utcnow()

    if service_key not in _service_last_called:
        return True, 0

    last_call = _service_last_called[service_key]
    cooldown = timedelta(minutes=cooldown_minutes)
    time_since_last = now - last_call

    if time_since_last >= cooldown:
        return True, 0

    remaining = cooldown - time_since_last
    remaining_seconds = int(remaining.total_seconds())
    return False, remaining_seconds


def _update_service_timestamp(service_name: str) -> None:
    """Update the last called timestamp for a service."""
    service_key = f"{DOMAIN}_{service_name}"
    _service_last_called[service_key] = dt_util.utcnow()


PLATFORMS: list[Platform] = [
    Platform.CLIMATE,
    Platform.SENSOR,
    Platform.SWITCH,
    # Number and Select entities removed - configuration sliders only in Options flow (Configure button)
    # This prevents duplicate controls in Controls panel
]


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Bring an entry made by an older EffektGuard up to date.

    1.1 -> 1.2: the median, which the setup stored by default, becomes the interquartile mean (see
    DEFAULT_INDOOR_TEMP_METHOD). Median and average stay selectable in Reconfigure.
    """
    if entry.minor_version < INTERQUARTILE_MEAN_MINOR_VERSION:
        data = dict(entry.data)
        if data.get(CONF_INDOOR_TEMP_METHOD) == INDOOR_TEMP_METHOD_MEDIAN:
            data[CONF_INDOOR_TEMP_METHOD] = INDOOR_TEMP_METHOD_INTERQUARTILE_MEAN
            _LOGGER.info(
                "Room sensors are now combined by their interquartile mean instead of the median "
                "(Reconfigure offers the median again)"
            )
        hass.config_entries.async_update_entry(
            entry, data=data, minor_version=INTERQUARTILE_MEAN_MINOR_VERSION
        )

    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up EffektGuard from a config entry."""
    _LOGGER.info("Setting up EffektGuard integration")

    # Initialize domain data storage
    hass.data.setdefault(DOMAIN, {})

    # Up to v1.0.3 the setup could suggest those of the other NIBE in this Home Assistant
    registry, offset = er.async_get(hass), entry.data.get(CONF_NIBE_ENTITY)
    for key in (CONF_DEGREE_MINUTES_ENTITY, CONF_NIBE_TEMP_LUX_ENTITY):
        if is_of_another_pump(registry, offset, entry.data.get(key) or ""):
            _LOGGER.warning("%s is another heat pump's and is not used", entry.data[key])
            hass.config_entries.async_update_entry(entry, data={**entry.data, key: None})

    # Create coordinator with dependency injection
    coordinator = await _create_coordinator(hass, entry)

    # Store coordinator
    hass.data[DOMAIN][entry.entry_id] = coordinator

    # Wait for first successful data fetch
    # This validates that all dependencies (MyUplink, spot price) are available
    # If not ready, raises ConfigEntryNotReady and HA will retry automatically
    await coordinator.async_config_entry_first_refresh()

    # Set up power sensor availability listener AFTER first refresh
    # This ensures coordinator is fully initialized before setting up event listeners
    # Event listener provides instant detection when external power sensor becomes available
    coordinator.setup_power_sensor_listener()
    coordinator.setup_lux_listener()

    # Home Assistant stops without unloading its config entries, so on a restart the coordinator's
    # shutdown never ran - and with it the cleanup of a hot-water boost EffektGuard started, which
    # ran on to NIBE's own lux timeout with nothing left to stop it. A shutdown job runs before
    # EVENT_HOMEASSISTANT_STOP, where a local transport (modbus, nibe_heatpump) closes and a stop
    # sent after it no longer reaches the pump. The shutdown is idempotent.
    entry.async_on_unload(hass.async_add_shutdown_job(HassJob(coordinator.async_shutdown)))

    # Forward setup to platforms (only if coordinator initialized successfully)
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Register services
    await _async_register_services(hass)

    # Listen for options updates
    entry.async_on_unload(entry.add_update_listener(async_reload_entry))

    _LOGGER.info("EffektGuard setup complete")
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry.

    Platforms unload FIRST. If one refuses, HA keeps the entry loaded and its entities
    alive - so the coordinator behind them must stay alive too. Shutting it down first
    left a loaded entry served by a dead coordinator: every sensor frozen on its last
    value, the control loop gone, nothing saying so.
    """
    _LOGGER.info("Unloading EffektGuard integration")

    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if not unload_ok:
        return False

    coordinator: EffektGuardCoordinator = hass.data[DOMAIN].get(entry.entry_id)
    if coordinator:
        # Leave the pump on its normal curve before the coordinator stops writing.
        await coordinator.async_hand_the_pump_back()
        try:
            await coordinator.async_shutdown()
            _LOGGER.debug("Coordinator shutdown complete")
        except (OSError, RuntimeError, ValueError) as err:
            _LOGGER.warning("Failed to shutdown coordinator cleanly: %s", err)

    hass.data[DOMAIN].pop(entry.entry_id, None)

    # Unregister services if this is the last config entry
    if not hass.data[DOMAIN]:
        _async_unregister_services(hass)

    return True


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Delete what this setup has stored."""
    # Home Assistant stops one that never started, but does not unload it: the actions would go to it,
    # not to the next setup. One whose unload failed or was interrupted runs on until the restart.
    if entry.state is ConfigEntryState.NOT_LOADED:
        hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    for version, key in (
        (EFFECT_STORAGE_VERSION, STORAGE_KEY),
        (LEARNING_STORAGE_VERSION, STORAGE_KEY_LEARNING),
    ):
        # Also the one without an id, which a removal up to v1.0.2 left
        in_use = {stored_as(key, other) for other in hass.config_entries.async_entries(DOMAIN)}
        for name in {stored_as(key, entry), key} - in_use:
            store = Store(hass, version, name)
            try:
                await store.async_remove()
            except OSError as err:
                _LOGGER.error("Could not delete %s: %s", store.path, err)


def _async_unregister_services(hass: HomeAssistant) -> None:
    """Unregister integration services when last config entry is removed."""
    services = [
        SERVICE_FORCE_OFFSET,
        SERVICE_RESET_PEAK_TRACKING,
        SERVICE_RESET_PRICE_COMPARISON,
        SERVICE_BOOST_HEATING,
        SERVICE_BOOST_DHW,
        SERVICE_CALCULATE_OPTIMAL_SCHEDULE,
    ]

    for service in services:
        if hass.services.has_service(DOMAIN, service):
            hass.services.async_remove(DOMAIN, service)
            _LOGGER.debug("Unregistered service: %s", service)

    _LOGGER.info("EffektGuard services unregistered successfully")


def _chosen(data: Mapping[str, Any]) -> dict[str, Any]:
    """What a setup is built from: entry.data without the switches' feature flags and empty fields.

    Settings are in entry.options.
    """
    feature_flags = {description.config_key for description in SWITCHES}
    return {key: value for key, value in data.items() if value and key not in feature_flags}


async def async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Handle a config-entry update: reload for other entities, hot-reload runtime settings.

    Hot-reloading (not tearing the entry down) preserves the startup grace period whose reset
    would block offset application, the entities that would otherwise flicker, and accumulated
    state (compressor stats, trends, thermal predictor).

    HA fires this listener on ANY entry change - data or options. entry.data holds the feature flags
    switch.py writes, read at the point of use, and what the adapters are built from at setup: the
    chosen entities, the pump model and how the room sensors combine. Only those need a full reload.
    """
    coordinator: EffektGuardCoordinator = hass.data[DOMAIN].get(entry.entry_id)
    if not coordinator:
        _LOGGER.warning("No coordinator found for options update")
        return

    if _chosen(entry.data) != _chosen(coordinator.data_at_setup):
        hass.config_entries.async_schedule_reload(entry.entry_id)
        return

    # Merge data and options - options override data for runtime settings
    merged_config = dict(entry.data)
    merged_config.update(entry.options)

    # Hot-reload runtime options without restart
    _LOGGER.info("Options updated, applying changes (no restart)")
    await coordinator.async_update_config(merged_config)

    # Tell the entities: the switches and the thermostat are VIEWS of this entry, and a view only
    # updates when asked. Without this the master switch kept displaying "on" for five minutes after
    # the thermostat wrote OFF, until the next coordinator refresh happened to re-render it.
    coordinator.async_update_listeners()


async def _create_coordinator(
    hass: HomeAssistant,
    entry: ConfigEntry,
) -> EffektGuardCoordinator:
    """Create coordinator with dependency injection.

    This factory function creates all dependencies and injects them into
    the coordinator following clean architecture principles.
    """
    # Create data adapters: the heat pump's by the manufacturer of its model
    model = HeatPumpModelRegistry.get_model_or_default(entry.data.get(CONF_HEAT_PUMP_MODEL))
    nibe_adapter = PUMP_ADAPTERS[model.manufacturer](hass, entry.data)
    gespot_adapter = GESpotAdapter(hass, entry.data)

    # weather_entity is written only to entry.data (config and reconfigure flows), never to
    # entry.options, so the adapter is built from entry.data alone.
    weather_adapter = WeatherAdapter(hass, dict(entry.data))

    # Create optimization components
    price_analyzer = PriceAnalyzer()
    effect_manager = EffectManager(hass, stored_as(STORAGE_KEY, entry))
    thermal_model = ThermalModel(thermal_mass=entry.options.get("thermal_mass", 1.0))

    # Create decision engine with all dependencies
    # Add latitude from Home Assistant config for climate zone detection
    # CRITICAL: Merge entry.data (switch states) and entry.options (runtime settings)
    engine_config = dict(entry.data)  # Start with switch states
    engine_config.update(entry.options)  # Overlay runtime options
    engine_config["latitude"] = hass.config.latitude
    engine_config[CONF_TARGET_INDOOR_TEMP] = held_target_of(engine_config)

    decision_engine = DecisionEngine(
        price_analyzer=price_analyzer,
        effect_manager=effect_manager,
        thermal_model=thermal_model,
        config=engine_config,
        thermal_predictor=None,  # Will be set after coordinator is created
        weather_learner=None,  # Will be set after coordinator is created
    )

    # Load persistent state for effect manager
    await effect_manager.async_load()

    # Create coordinator
    coordinator = EffektGuardCoordinator(
        hass=hass,
        nibe_adapter=nibe_adapter,
        gespot_adapter=gespot_adapter,
        weather_adapter=weather_adapter,
        decision_engine=decision_engine,
        effect_manager=effect_manager,
        entry=entry,
    )

    # Initialize learning modules
    await coordinator.async_initialize_learning()

    # Connect thermal predictor and weather learner to decision engine
    # CRITICAL: Use adaptive learning model for UFH-specific prediction horizons (enoch85 feedback)
    # It carries the owner's thermal mass, as the rest of the engine was built from it above
    # and as a hot reload writes it (async_update_config). Swapped in bare, the price layer's
    # look-ahead and the learned pre-heat ran on 1.0, or on what learning last saved, after every
    # restart until the options were saved again.
    coordinator.adaptive_learning.thermal_mass = thermal_model.thermal_mass
    decision_engine.thermal = coordinator.adaptive_learning  # AdaptiveThermalModel
    decision_engine.predictor = coordinator.thermal_predictor
    decision_engine.weather_learner = coordinator.weather_learner
    decision_engine.weather_comp_layer.weather_learner = coordinator.weather_learner

    # Connect heat pump model to decision engine
    decision_engine.heat_pump_model = coordinator.heat_pump_model

    return coordinator


async def _async_register_services(hass: HomeAssistant) -> None:
    """Register integration services.

    - force_offset: Manual heating curve override
    - reset_peak_tracking: Reset monthly peak data
    - reset_price_comparison: Start the monthly price-timing comparison again
    - boost_heating: Emergency comfort boost
    - boost_dhw: Manual DHW heating boost
    - calculate_optimal_schedule: Preview 24h optimization
    """

    def get_coordinator(hass: HomeAssistant) -> EffektGuardCoordinator | None:
        """Get first available coordinator from domain data."""
        domain_data = hass.data.get(DOMAIN, {})
        for coordinator in domain_data.values():
            if isinstance(coordinator, EffektGuardCoordinator):
                return coordinator
        return None

    async def force_offset_handler(call) -> None:
        """Handle force_offset service call.

        Allows manual override of heating curve offset for specified duration.
        Useful for testing or manual adjustments.

        Rate limited to prevent excessive calls.
        """
        # Check cooldown
        is_allowed, remaining = _check_service_cooldown("force_offset", SERVICE_RATE_LIMIT_MINUTES)
        if not is_allowed:
            raise ServiceValidationError(
                f"Service called too soon. Cooldown: {remaining} seconds remaining"
            )

        coordinator = get_coordinator(hass)
        if not coordinator:
            raise ServiceValidationError("No EffektGuard coordinator found")

        offset = call.data[ATTR_OFFSET]
        duration = call.data.get(ATTR_DURATION, 60)

        _LOGGER.info("Force offset service called: offset=%s, duration=%s", offset, duration)

        # Validate offset range (should be caught by schema, but double-check)
        if not MIN_OFFSET <= offset <= MAX_OFFSET:
            raise ServiceValidationError(
                f"Offset {offset} outside valid range [{MIN_OFFSET}, {MAX_OFFSET}]"
            )

        if not coordinator.optimization_enabled:
            raise ServiceValidationError(
                "EffektGuard is OFF. Turn optimization on before forcing an offset."
            )

        await coordinator.async_apply_manual_override(offset, duration)

        # Update last called timestamp
        _update_service_timestamp("force_offset")

        _LOGGER.info("Manual offset override set: %s°C for %s minutes", offset, duration)

    async def reset_peak_tracking_handler(call) -> None:
        """Handle reset_peak_tracking service call.

        Resets monthly peak tracking. Use at start of new billing period
        to clear previous month's peak data.
        """
        coordinator = get_coordinator(hass)
        if not coordinator:
            raise ServiceValidationError("No EffektGuard coordinator found")

        _LOGGER.info("Reset peak tracking service called")

        # Reset peaks in effect manager
        coordinator.effect.reset_monthly_peaks()

        # Save cleared state
        await coordinator.effect.async_save()

        # Update coordinator data
        await coordinator.async_request_refresh()

        _LOGGER.info("Monthly peak tracking reset successfully")

    async def reset_price_comparison_handler(call) -> None:
        """Handle reset_price_comparison service call.

        Starts the monthly price-timing comparison again: its recorded days and today so far are
        cleared, for example after a wrong price or power reading.
        """
        coordinator = get_coordinator(hass)
        if not coordinator:
            raise ServiceValidationError("No EffektGuard coordinator found")

        _LOGGER.info("Reset price comparison service called")

        await coordinator.async_reset_price_comparison()

    async def boost_heating_handler(call) -> None:
        """Handle boost_heating service call.

        Emergency boost mode: maximize heating regardless of cost.
        Useful for quick temperature recovery or unexpected cold periods.

        Rate limited to prevent excessive calls.
        """
        # Check cooldown
        is_allowed, remaining = _check_service_cooldown(
            "boost_heating", HEATING_BOOST_COOLDOWN_MINUTES
        )
        if not is_allowed:
            remaining_minutes = int(remaining / 60)
            raise ServiceValidationError(
                f"Service called too soon. Cooldown: {remaining_minutes} minutes remaining"
            )

        coordinator = get_coordinator(hass)
        if not coordinator:
            raise ServiceValidationError("No EffektGuard coordinator found")

        duration = call.data.get(ATTR_DURATION, 120)

        _LOGGER.info("Boost heating service called: duration=%s minutes", duration)

        boost_offset = MAX_OFFSET  # +10°C
        if not coordinator.optimization_enabled:
            raise ServiceValidationError(
                "EffektGuard is OFF. Turn optimization on before boosting heating."
            )

        await coordinator.async_apply_manual_override(boost_offset, duration)

        # Update last called timestamp
        _update_service_timestamp("boost_heating")

        _LOGGER.info("Heating boost activated: +%s°C for %s minutes", boost_offset, duration)

    async def boost_dhw_handler(call) -> None:
        """Handle boost_dhw service call.

        Manual DHW heating boost via the configured temporary-lux entity: the MyUplink switch
        (parameter 50004) or an input_boolean helper bridged to nibe_heatpump's select.

        Rate limited to prevent excessive calls.
        """
        # Check cooldown
        is_allowed, remaining = _check_service_cooldown("boost_dhw", DHW_BOOST_COOLDOWN_MINUTES)
        if not is_allowed:
            remaining_minutes = int(remaining / 60)
            raise ServiceValidationError(
                f"Service called too soon. Cooldown: {remaining_minutes} minutes remaining"
            )

        coordinator = get_coordinator(hass)
        if not coordinator:
            raise ServiceValidationError("No EffektGuard coordinator found")

        duration = call.data.get(ATTR_DURATION, DHW_BOOST_DEFAULT_DURATION_MINUTES)

        # No target_temp: temporary lux is a switch and the pump heats to its own lux temperature,
        # so there is nothing to set. duration is enforced here - the coordinator ends the boost.
        _LOGGER.info("Boost DHW service called: duration=%s minutes", duration)

        # Get temporary lux entity from config
        temp_lux_entity = coordinator.config_entry.data.get(CONF_NIBE_TEMP_LUX_ENTITY)

        if not temp_lux_entity:
            message = f"No hot-water control entity is configured. {coordinator.nibe.boost_hint}"
            _LOGGER.warning(message)
            raise ServiceValidationError(message)

        # Go through the coordinator, not straight at the switch: that records the boost as OURS
        # (so unload stops it) and opens the user window (so the price optimizer does not cancel it
        # on the next cycle).
        try:
            await coordinator.async_start_dhw_boost(duration, dt_util.utcnow())
        except HomeAssistantError as err:
            raise ServiceValidationError(str(err)) from err

        # The lux switch is on - the entities just need to catch up.
        await coordinator.async_request_refresh()

        # Update last called timestamp
        _update_service_timestamp("boost_dhw")

        _LOGGER.info(
            "DHW boost activated via %s temporary lux on %s for %s minutes. The pump decides "
            "the lux temperature; EffektGuard ends the boost when the window closes, unless "
            "%s's own lux timeout or the safety stop (degree minutes at the immersion "
            "limit, or the house below its safety floor) ends it first.",
            coordinator.nibe.manufacturer,
            temp_lux_entity,
            duration,
            coordinator.nibe.manufacturer,
        )

    async def calculate_optimal_schedule_handler(call):
        """Handle calculate_optimal_schedule service call.

        Returns 24-hour preview of optimization decisions based on current
        price forecast, weather, and system state.
        """
        coordinator = get_coordinator(hass)
        if not coordinator:
            _LOGGER.error("No EffektGuard coordinator found")
            return {"error": "No coordinator found"}

        _LOGGER.info("Calculate optimal schedule service called")

        try:
            # Get current data
            if not coordinator.data:
                return {"error": "No coordinator data available"}

            nibe_data = coordinator.data.get("nibe")
            price_data = coordinator.data.get("price")

            if not all([nibe_data, price_data]):
                return {
                    "error": f"Missing required data ({coordinator.nibe.manufacturer} or price)"
                }

            # Calculate hourly schedule for next 24 hours
            schedule = []
            now = dt_util.utcnow()

            for hour_offset in range(24):
                # Real hours ahead, stepped in UTC; the local clock is for the labels below
                forecast_time = now + timedelta(hours=hour_offset)
                local_time = dt_util.as_local(forecast_time)

                # Locate the native interval by timestamp: positions and
                # classifications stay aligned even on 92/100-quarter DST days
                index = price_data.get_period_index(forecast_time)
                if index is not None:
                    period = price_data.today[index]
                    classification = coordinator.engine.price.get_current_classification(index)
                else:
                    tomorrow_index = price_data.get_tomorrow_period_index(forecast_time)
                    if tomorrow_index is not None:
                        period = price_data.tomorrow[tomorrow_index]
                        classification = coordinator.engine.price.get_tomorrow_classification(
                            tomorrow_index
                        )
                    else:
                        period = None
                        classification = "unknown"

                # Calculate what decision would be made for this time
                # Simplified preview - doesn't include all layers
                if period:
                    base_offset = coordinator.engine.price.get_base_offset(
                        period.quarter_of_day, classification, period.is_daytime
                    )
                    estimated_offset = base_offset
                else:
                    estimated_offset = 0.0

                schedule.append(
                    {
                        "time": local_time.strftime("%Y-%m-%d %H:%M"),
                        "hour": local_time.hour,
                        "quarter": period.quarter_of_day if period else None,
                        "classification": classification,
                        "estimated_offset": round(estimated_offset, 2),
                        "price": round(period.price, 3) if period else None,
                        "is_daytime": period.is_daytime if period else None,
                    }
                )

            _LOGGER.info("Calculated optimal schedule for next 24 hours")
            return {"schedule": schedule, "generated_at": dt_util.as_local(now).isoformat()}

        except (AttributeError, KeyError, ValueError, TypeError) as err:
            _LOGGER.error("Failed to calculate optimal schedule: %s", err)
            return {"error": str(err)}

    # Define service schemas
    force_offset_schema = vol.Schema(
        {
            vol.Required(ATTR_OFFSET): vol.All(
                vol.Coerce(float), vol.Range(min=MIN_OFFSET, max=MAX_OFFSET)
            ),
            vol.Optional(ATTR_DURATION, default=60): vol.All(
                vol.Coerce(int), vol.Range(min=0, max=480)
            ),
        }
    )

    reset_peak_tracking_schema = vol.Schema({})

    reset_price_comparison_schema = vol.Schema({})

    boost_heating_schema = vol.Schema(
        {
            vol.Optional(ATTR_DURATION, default=120): vol.All(
                vol.Coerce(int), vol.Range(min=30, max=360)
            ),
        }
    )

    boost_dhw_schema = vol.Schema(
        {
            vol.Optional(ATTR_DURATION, default=DHW_BOOST_DEFAULT_DURATION_MINUTES): vol.All(
                vol.Coerce(int),
                vol.Range(min=DHW_BOOST_MIN_DURATION_MINUTES, max=DHW_BOOST_MAX_DURATION_MINUTES),
            ),
        }
    )

    calculate_optimal_schedule_schema = vol.Schema({})

    # Register services (only if not already registered)
    if not hass.services.has_service(DOMAIN, SERVICE_FORCE_OFFSET):
        hass.services.async_register(
            DOMAIN,
            SERVICE_FORCE_OFFSET,
            force_offset_handler,
            schema=force_offset_schema,
        )
        _LOGGER.debug("Registered service: %s", SERVICE_FORCE_OFFSET)

    if not hass.services.has_service(DOMAIN, SERVICE_RESET_PEAK_TRACKING):
        hass.services.async_register(
            DOMAIN,
            SERVICE_RESET_PEAK_TRACKING,
            reset_peak_tracking_handler,
            schema=reset_peak_tracking_schema,
        )
        _LOGGER.debug("Registered service: %s", SERVICE_RESET_PEAK_TRACKING)

    if not hass.services.has_service(DOMAIN, SERVICE_RESET_PRICE_COMPARISON):
        hass.services.async_register(
            DOMAIN,
            SERVICE_RESET_PRICE_COMPARISON,
            reset_price_comparison_handler,
            schema=reset_price_comparison_schema,
        )
        _LOGGER.debug("Registered service: %s", SERVICE_RESET_PRICE_COMPARISON)

    if not hass.services.has_service(DOMAIN, SERVICE_BOOST_HEATING):
        hass.services.async_register(
            DOMAIN,
            SERVICE_BOOST_HEATING,
            boost_heating_handler,
            schema=boost_heating_schema,
        )
        _LOGGER.debug("Registered service: %s", SERVICE_BOOST_HEATING)

    if not hass.services.has_service(DOMAIN, SERVICE_BOOST_DHW):
        hass.services.async_register(
            DOMAIN,
            SERVICE_BOOST_DHW,
            boost_dhw_handler,
            schema=boost_dhw_schema,
        )
        _LOGGER.debug("Registered service: %s", SERVICE_BOOST_DHW)

    if not hass.services.has_service(DOMAIN, SERVICE_CALCULATE_OPTIMAL_SCHEDULE):
        hass.services.async_register(
            DOMAIN,
            SERVICE_CALCULATE_OPTIMAL_SCHEDULE,
            calculate_optimal_schedule_handler,
            schema=calculate_optimal_schedule_schema,
            # SupportsResponse.OPTIONAL, not a bare True: HA compares this by identity, so True
            # passes `is not SupportsResponse.NONE` but fails `is SupportsResponse.OPTIONAL`,
            # advertising the service as response-REQUIRED. The handler returns a dict or nothing.
            supports_response=SupportsResponse.OPTIONAL,
        )
        _LOGGER.debug("Registered service: %s", SERVICE_CALCULATE_OPTIMAL_SCHEDULE)

    _LOGGER.info("EffektGuard services registered successfully")
