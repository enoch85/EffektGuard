"""Shared base of the heat pump adapters: the pump's state, and how it is read and written.

An adapter reads a heat pump from existing Home Assistant entities and writes to them. It never
calls external APIs. The core calls nothing but PumpAdapter, in the engine's units (curve offset
and degree minutes): a brand's adapter fills in the tables and replaces the steps that its pump
does differently.
"""

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.util import dt as dt_util

from ..const import (
    CONF_ADDITIONAL_INDOOR_SENSORS,
    CONF_DEGREE_MINUTES_ENTITY,
    CONF_INDOOR_TEMP_METHOD,
    CONF_NIBE_ENTITY,
    CONF_POWER_SENSOR_ENTITY,
    DEFAULT_BASE_POWER,
    DEFAULT_INDOOR_TEMP,
    DEFAULT_INDOOR_TEMP_METHOD,
    DOMAIN,
    INDOOR_SENSOR_PLAUSIBLE_MAX,
    INDOOR_SENSOR_PLAUSIBLE_MIN,
    NIBE_DEVICE_PLATFORMS,
    PUMP_DISCOVERY_MAX_ATTEMPTS,
    PUMP_DISCOVERY_RANK_LIVE,
    PUMP_DISCOVERY_RANK_LIVE_UNREGISTERED,
    PUMP_DISCOVERY_RANK_MANUAL,
    PUMP_DISCOVERY_RANK_REGISTRY_ONLY,
    PUMP_DISCOVERY_SLOW_RETRY_CYCLES,
    PUMP_MANUAL_OVERRIDE_KEYS,
    PUMP_OFFSET_RESYNC_MINUTES,
    PUMP_OUTDOOR_PLAUSIBLE_MAX,
    PUMP_OUTDOOR_PLAUSIBLE_MIN,
    PUMP_POWER_FACTOR,
    PUMP_READING_MAX_AGE_MINUTES,
    PUMP_TEMPERATURE_KEYS,
    PUMP_UNKNOWN_VALUE_MARKERS,
    PUMP_VOLTAGE_PER_PHASE,
    PUMP_WATER_PLAUSIBLE_MAX,
    PUMP_WATER_PLAUSIBLE_MIN,
    SERVICE_RATE_LIMIT_MINUTES,
    TEMP_FACTOR_MAX,
    TEMP_FACTOR_MIN,
    UPDATE_INTERVAL_MINUTES,
)
from ..utils.offset import integer_offset_for
from ..utils.power import power_kw_from_state
from ..utils.room_temperature import combine_room_temperatures
from ..utils.temperature import TEMPERATURE_UNITS, to_celsius

if TYPE_CHECKING:
    from ..models.types import AdapterConfigDict

_LOGGER = logging.getLogger(__name__)


@dataclass
class PumpState:
    """Current state of the heat pump.

    All temperatures in °C, power in kW, currents in Amps.
    """

    outdoor_temp: float
    indoor_temp: float
    supply_temp: float  # Flow/supply temperature
    return_temp: float | None
    degree_minutes: float
    current_offset: float
    is_heating: bool
    is_hot_water: bool | None  # None: the pump does not say what the compressor serves
    timestamp: datetime
    dhw_top_temp: float | None = None  # Hot water top - optional
    dhw_charging_temp: float | None = None  # Hot water charging/bottom - optional
    dhw_amount_minutes: float | None = None  # Hot water amount available (minutes) - optional
    phase1_current: float | None = None  # Phase 1 current - optional
    phase2_current: float | None = None  # Phase 2 current - optional
    phase3_current: float | None = None  # Phase 3 current - optional
    compressor_hz: int | None = None  # Compressor speed in the adapter's compressor_unit - optional
    # The highest speed the pump allows itself right now - optional, and not published by every pump
    compressor_hz_max: int | None = None
    immersion_power_kw: float | None = None  # The immersion heater's power - optional
    power_kw: float | None = None  # Total power consumption in kW - optional
    # True when power_kw is a temperature-derived estimate, not a measurement. It rides in the same
    # field as a real reading, so anything that reports or bills consumption must check this first
    # or it presents a guess as actual consumption.
    power_is_estimated: bool = False
    # False when no indoor sensor could be read and indoor_temp is the DEFAULT_INDOOR_TEMP
    # placeholder. No room sensor is a legitimate setup - the pump runs on degree minutes and the
    # heating curve - but comfort-reasoning layers must abstain rather than trust the
    # placeholder, which equals the usual target and yields a deviation of exactly 0.0.
    indoor_temp_valid: bool = True
    # False when current_offset is the 0 of a control entity that cannot be read
    current_offset_valid: bool = True
    # The supply that the pump aims at, offset included, from an adapter whose pump starts and stops
    # and so swings the measured supply far around it - optional
    supply_target: float | None = None
    # The sensor that the degree minutes were read from. None: the adapter computed them - optional
    degree_minutes_entity: str | None = None

    @property
    def flow_temp(self) -> float:
        """Alias for supply_temp (flow temperature = supply temperature)."""
        return self.supply_temp

    @property
    def dhw_temp(self) -> float | None:
        """Primary DHW temperature for heating decisions (the charging sensor).

        Returns the charging (bottom) sensor if available, falls back to the top sensor if not.

        The charging sensor is preferred because:
        - Drops faster when hot water is used (bottom of tank cools first)
        - Provides early warning that heating is needed
        - The top stays hot until tank is nearly empty (too late for proactive heating)

        The top sensor is useful for Legionella detection (monitors peak temperatures),
        but the charging sensor is better for triggering DHW heating cycles.
        """
        return self.dhw_charging_temp if self.dhw_charging_temp is not None else self.dhw_top_temp


def is_of_another_pump(
    registry: er.EntityRegistry, offset_entity: str | None, entity_id: str
) -> bool:
    """Whether an entity is of another NIBE in this Home Assistant than the picked offset is.

    Told only within one integration, by its devices: the same pump can be in both, and what
    neither of them made, such as a room thermometer, is no pump's.
    """
    offset, entry = registry.async_get(offset_entity or ""), registry.async_get(entity_id)
    return bool(
        offset
        and entry
        and entry.platform == offset.platform
        and entry.platform in NIBE_DEVICE_PLATFORMS
        and entry.device_id != offset.device_id
    )


def _control_interval(moment: datetime) -> int:
    """The control interval `moment` falls in, counted on the absolute timeline."""
    return int(moment.timestamp() // timedelta(minutes=UPDATE_INTERVAL_MINUTES).total_seconds())


class PumpAdapter(ABC):
    """Abstract base class for the heat pump adapters, one per brand.

    A brand fills in the tables and replaces the steps that its pump does differently. A reading
    that finds no entity is None, and without an increased-ventilation switch there is no
    ventilation control.
    """

    manufacturer: str  # As the brand's model profiles give it
    # The unit of the compressor's speed. With another one than Hz the adapter gives the maximum
    # (compressor_hz_max) with every speed: the limits that the core assumes without one are in Hz
    compressor_unit: str
    # For the log and error texts: the integrations the entities come from, the brand's own name of
    # each sensor, and what to check when a reading cannot be a temperature
    sources: str
    sensor_names: dict[str, str]
    implausible_hint: str
    # And where the pump's own power, the tank's temperature and a hot-water boost come from, and
    # which function of the pump heats the tank against legionella
    power_hint: str
    tank_hint: str
    boost_hint: str
    hygiene_hint: str
    # For discovery: the readings looked for again while missing, the ones looked for in the same
    # way without replacing what is found, and the switches by a part of their entity id
    core_keys: tuple[str, ...]
    late_keys: tuple[str, ...]
    switch_patterns: dict[str, list[str]] = {}

    def __init__(self, hass: HomeAssistant, config: "AdapterConfigDict"):
        """Initialize the adapter.

        Args:
            hass: Home Assistant instance
            config: Configuration dictionary with entity IDs
        """
        self.hass = hass
        self._degree_minutes_entity = config.get(CONF_DEGREE_MINUTES_ENTITY)  # Optional
        self._degree_minutes_source: str | None = None  # The sensor last read for them
        self._power_sensor_entity = config.get(CONF_POWER_SENSOR_ENTITY)  # Optional
        self._additional_indoor_sensors = config.get(CONF_ADDITIONAL_INDOOR_SENSORS, [])  # Optional
        self._indoor_temp_method = config.get(CONF_INDOOR_TEMP_METHOD, DEFAULT_INDOOR_TEMP_METHOD)
        # Manual entity overrides beat pattern discovery (issue #18: Modbus/renamed
        # entities cannot rely on name patterns). The offset entity the user picked
        # in the setup is authoritative for the write path.
        self._manual_overrides: dict[str, str] = {}
        if config.get(CONF_NIBE_ENTITY):
            self._manual_overrides["offset"] = config[CONF_NIBE_ENTITY]
        if self._degree_minutes_entity:
            self._manual_overrides["degree_minutes"] = self._degree_minutes_entity
        for cache_key, conf_key in PUMP_MANUAL_OVERRIDE_KEYS.items():
            if config.get(conf_key):
                self._manual_overrides[cache_key] = config[conf_key]
        self._last_write: datetime | None = None
        self._last_ventilation_write: datetime | None = None
        # Rank of each cached discovery result, persisted across discovery
        # passes so a live entity found later still displaces a registry-only
        # entry cached during startup
        self._entity_ranks: dict[str, int] = {}
        # Seed overrides immediately: consumers like the coordinator's offset
        # sync read entity_cache before the first discovery pass runs
        self._entity_cache: dict[str, str] = dict(self._manual_overrides)
        for key in self._manual_overrides:
            self._entity_ranks[key] = PUMP_DISCOVERY_RANK_MANUAL
        self._discovery_attempts: int = 0
        self._cycles_since_discovery: int = 0
        # What a look for a late sensor leaves as it is (empty in every other look)
        self._settled_keys: set[str] = set()
        self._seen_entities: set[str] = set()  # those that have had a state
        # Track last integer offset sent to the pump (to avoid redundant writes)
        self._last_offset: int | None = None

    @property
    def entity_cache(self) -> dict[str, str]:
        """Public access to discovered entity cache."""
        return self._entity_cache

    @property
    def power_sensor_entity(self) -> str | None:
        """Public access to configured power sensor entity."""
        return self._power_sensor_entity

    async def discover_entities(self) -> None:
        """Look for the pump's entities, and log what was found."""
        previous_cache = dict(self._entity_cache)
        self._find_entities()

        # Log results only when they changed (rediscovery runs during startup
        # while core sensors are missing - identical repeats are just noise)
        if self._entity_cache != previous_cache:
            self._log_found_entities()

    def _resolved(self, key: str) -> bool:
        """Whether it has an entity, and not only a registry entry that never had a state."""
        return key in self._entity_cache and (
            self._entity_ranks.get(key, PUMP_DISCOVERY_RANK_LIVE)
            < PUMP_DISCOVERY_RANK_REGISTRY_ONLY
            or self._entity_cache[key] in self._seen_entities
        )

    async def get_current_state(self) -> PumpState:
        """Read current heat pump state from entities.

        Missing entities are read as safe defaults - see the per-field
        defaults below and the discovery warnings in _log_found_entities.

        Returns:
            PumpState with current readings
        """
        # Discover the entities if not cached. Re-discover while core sensors
        # are missing OR only backed by registry entries without a live state
        # yet: source integrations may create their entities AFTER our first
        # pass during HA startup, and a stale registry id must not permanently
        # block the live entity (issue #18).
        # Capped: a sensor still absent after PUMP_DISCOVERY_MAX_ATTEMPTS
        # cycles does not exist in this setup (e.g. no room sensor).
        core_unresolved = any(
            key not in self._entity_cache
            or self._entity_ranks.get(key, PUMP_DISCOVERY_RANK_LIVE)
            >= PUMP_DISCOVERY_RANK_REGISTRY_ONLY
            for key in self.core_keys
        )
        self._seen_entities.update(
            entity_id
            for entity_id in self._entity_cache.values()
            if self.hass.states.get(entity_id) is not None
        )
        late_unresolved = not all(map(self._resolved, self.late_keys))
        self._cycles_since_discovery += 1
        if not self._entity_cache or (
            (core_unresolved or late_unresolved)
            and (
                self._discovery_attempts < PUMP_DISCOVERY_MAX_ATTEMPTS
                or self._cycles_since_discovery >= PUMP_DISCOVERY_SLOW_RETRY_CYCLES
            )
        ):
            if not core_unresolved:  # leave what is found as it is, and what is written to
                self._settled_keys = {"offset", "increased_ventilation"}
                self._settled_keys.update(filter(self._resolved, self._entity_cache))
            try:
                await self.discover_entities()
            finally:
                self._settled_keys = set()

        # --- REQUIRED readings -------------------------------------------------------
        # These three drive every control decision. Never substitute a plausible constant for a
        # missing OR implausible one - that makes a broken install indistinguishable from a healthy
        # one and still writes an offset. (A Modbus sensor missing `scale: 0.1` reports deci-degrees
        # raw: -3.2 C arrives as -32.0 C.) Refuse instead, and let the coordinator degrade -
        # startup_pending before the first success, UpdateFailed after - so nothing is written.
        outdoor_temp = self._plausible(
            await self._read_temperature(self._entity_cache.get("outdoor_temp")),
            PUMP_OUTDOOR_PLAUSIBLE_MIN,
            PUMP_OUTDOOR_PLAUSIBLE_MAX,
            f"outdoor temperature ({self.sensor_names['outdoor_temp']})",
        )
        supply_temp = self._plausible(
            await self._read_temperature(self._entity_cache.get("supply_temp")),
            PUMP_WATER_PLAUSIBLE_MIN,
            PUMP_WATER_PLAUSIBLE_MAX,
            f"supply temperature ({self.sensor_names['supply_temp']})",
        )

        degree_minutes = await self._read_degree_minutes()

        missing = [
            name
            for name, value in (
                (f"outdoor temperature ({self.sensor_names['outdoor_temp']})", outdoor_temp),
                (f"supply/flow temperature ({self.sensor_names['supply_temp']})", supply_temp),
                ("degree minutes", degree_minutes),
            )
            if value is None
        ]
        if missing:
            raise UpdateFailed(
                f"Cannot read required {self.manufacturer} sensors: "
                + ", ".join(missing)
                + ". EffektGuard will not control the heat pump on incomplete data. "
                f"Check that the source integration ({self.sources}) is "
                "loaded and its entities are available, or set the matching manual entity "
                "overrides in the EffektGuard options."
            )

        # --- OPTIONAL readings -------------------------------------------------------
        # Indoor temperature: no room sensor is legitimate - the pump runs on degree
        # minutes and the heating curve. Keep the placeholder for display but mark it invalid so
        # comfort layers abstain instead of reading a 0.0 deviation from a value that IS the target.
        # Apply the plausibility band to the pump's own sensor too, not just the user's extra ones:
        # one reporting 213.0 C (a scale typo for 21.3) once drove a -10.0 C command at critical
        # weight. An implausible one is treated as no room sensor, which is handled correctly.
        measured_indoor = self._plausible(
            await self._read_temperature(self._entity_cache.get("indoor_temp")),
            INDOOR_SENSOR_PLAUSIBLE_MIN,
            INDOOR_SENSOR_PLAUSIBLE_MAX,
            f"indoor temperature ({self.sensor_names['indoor_temp']})",
        )
        indoor_temp_valid = measured_indoor is not None
        indoor_temp = measured_indoor if indoor_temp_valid else DEFAULT_INDOOR_TEMP

        # Pass the MEASURED value, never the placeholder: _calculate_multi_sensor_temperature's
        # docstring forbids seeding the combination with DEFAULT_INDOOR_TEMP, which would drag the
        # combined reading toward the target and mask a real deviation.
        if self._additional_indoor_sensors:
            combined = await self._calculate_multi_sensor_temperature(measured_indoor)
            if combined is not None:
                indoor_temp = combined
                indoor_temp_valid = True

        return_temp = self._plausible(
            await self._read_temperature(self._entity_cache.get("return_temp")),
            PUMP_WATER_PLAUSIBLE_MIN,
            PUMP_WATER_PLAUSIBLE_MAX,
            f"return temperature ({self.sensor_names['return_temp']})",
        )

        # Read current offset. The register changes only when it is written, and a template number
        # (docs/LOCAL_MODBUS.md's recipe) reports only when its value changes, so half an hour of
        # silence is a steady offset, not a dead sensor. Aged out, it read as 0.0 while the register
        # held its value: the anti-windup could not see a held raise, and the offset sensor showed
        # 0. The readings that prove the pump is alive - the required ones above - keep it.
        current_offset = await self._read_entity_float(
            self._entity_cache.get("offset"), check_age=False
        )

        # Read DHW temperatures (optional - top, charging/bottom)
        dhw_top_temp = await self._read_temperature(self._entity_cache.get("dhw_top_temp"))
        dhw_charging_temp = await self._read_temperature(
            self._entity_cache.get("dhw_charging_temp")
        )

        # Read DHW amount (hot water minutes available) - the pump calculates this
        dhw_amount_minutes = await self._read_entity_float(
            self._entity_cache.get("dhw_amount"), default=None
        )

        # Log DHW sensor status
        if dhw_top_temp is not None:
            _LOGGER.debug(
                "DHW top temperature (%s): %.1f°C", self.sensor_names["dhw_top_temp"], dhw_top_temp
            )
        if dhw_charging_temp is not None:
            _LOGGER.debug(
                "DHW charging temperature (%s): %.1f°C",
                self.sensor_names["dhw_charging_temp"],
                dhw_charging_temp,
            )
        if dhw_amount_minutes is not None:
            _LOGGER.debug("DHW amount available: %.1f minutes", dhw_amount_minutes)

        # Read phase current sensors (optional)
        phase1_current = await self._read_entity_float(
            self._entity_cache.get("phase1_current"), default=None
        )
        phase2_current = await self._read_entity_float(
            self._entity_cache.get("phase2_current"), default=None
        )
        phase3_current = await self._read_entity_float(
            self._entity_cache.get("phase3_current"), default=None
        )
        compressor_hz = await self._read_entity_float(
            self._entity_cache.get("compressor_hz"), default=None
        )
        compressor_hz_max = await self._read_entity_float(
            self._entity_cache.get("compressor_hz_max"), default=None
        )
        immersion_power_kw = await self._read_entity_float(
            self._entity_cache.get("immersion_power"), default=None
        )

        is_heating, is_hot_water = await self._read_compressor_activity(compressor_hz)

        # Log current sensors if available
        if phase1_current is not None:
            _LOGGER.debug(
                "Phase currents (%s): L1=%.1fA, L2=%.1fA, L3=%.1fA",
                self.sensor_names["phase_currents"],
                phase1_current,
                phase2_current or 0.0,
                phase3_current or 0.0,
            )

        # Read power consumption. It may be a measurement or a temperature-derived estimate, and
        # the two are not interchangeable - the flag travels with the number so nothing has to
        # guess later.
        power_kw, power_is_estimated = await self.get_power_consumption()
        if power_kw is not None:
            _LOGGER.debug(
                "Power consumption: %.2f kW (%s)",
                power_kw,
                "estimated from temperatures" if power_is_estimated else "measured",
            )

        return PumpState(
            outdoor_temp=outdoor_temp,
            indoor_temp=indoor_temp,
            supply_temp=supply_temp,
            return_temp=return_temp,
            degree_minutes=degree_minutes,
            degree_minutes_entity=self._degree_minutes_source,
            current_offset=current_offset or 0.0,
            current_offset_valid=current_offset is not None,
            is_heating=is_heating,
            is_hot_water=is_hot_water,
            timestamp=dt_util.utcnow(),
            dhw_top_temp=dhw_top_temp,
            dhw_charging_temp=dhw_charging_temp,
            dhw_amount_minutes=dhw_amount_minutes,
            phase1_current=phase1_current,
            phase2_current=phase2_current,
            phase3_current=phase3_current,
            compressor_hz=int(compressor_hz) if compressor_hz is not None else None,
            compressor_hz_max=int(compressor_hz_max) if compressor_hz_max is not None else None,
            immersion_power_kw=immersion_power_kw,
            power_kw=power_kw,
            power_is_estimated=power_is_estimated,
            indoor_temp_valid=indoor_temp_valid,
        )

    async def set_curve_offset(self, offset: float, *, force_write: bool = False) -> int | None:
        """Set the heating curve offset via the pump's control entity.

        The offset is written in whole degrees, while the engine
        calculates fractional offsets. Only the whole degrees of the pending demand (the engine's
        offset minus what the register holds) are written - TRUNCATED with int(), never rounded -
        so the fraction stays pending for the next cycle and the register is not rewritten every
        five minutes as demand wanders across a boundary. See utils/offset.py.

        Args:
            offset: Calculated offset value in °C (e.g., -1.24, +0.87)
            force_write: Bypass cooldown and deadband for a safety transition such as OFF.

        Returns:
            Integer written to the pump, or None if the write was skipped or failed.
        """
        # One write per control interval. Measured as five minutes since the last write, a cycle
        # whose read and decide work ran a few milliseconds faster than the one before it fell
        # inside the limit and was skipped, so the register followed a cycle late - about every
        # other write on consecutive cycles. Cycles run at :X0:10 and :X5:10, each inside its own
        # interval whatever its work took.
        now = dt_util.utcnow()
        if (
            not force_write
            and self._last_write
            and _control_interval(self._last_write) == _control_interval(now)
        ):
            _LOGGER.debug("Skipping offset write: this control interval has already written")
            return None

        # Get offset entity
        offset_entity = self._entity_cache.get("offset")
        if not offset_entity:
            _LOGGER.error("No offset entity found")
            return None

        # Check entity is available
        state = self.hass.states.get(offset_entity)
        if not state or state.state in ["unavailable", "unknown"]:
            _LOGGER.warning(
                "Offset entity %s not ready (state: %s), skipping write",
                offset_entity,
                state.state if state else "None",
            )
            return None

        # Sync with the entity's actual value on first call, and re-sync when
        # the entity disagrees with our bookkeeping and we have not written
        # recently: the offset can change externally (pump display, another
        # automation) or a fire-and-forget write may have failed silently.
        entity_offset = self.held_offset()

        resync_window_passed = self._last_write is None or now - self._last_write >= timedelta(
            minutes=PUMP_OFFSET_RESYNC_MINUTES
        )
        if entity_offset is not None and (
            self._last_offset is None
            or (entity_offset != self._last_offset and resync_window_passed)
        ):
            self._last_offset = entity_offset
            _LOGGER.info(
                "✓ Synced with %s: register holds %d°C (engine asked for %.2f°C)",
                self.manufacturer,
                self._last_offset,
                offset,
            )
        elif self._last_offset is None:
            self._last_offset = 0

        # The integer the register should hold; the rounding, deadband and clamping live in
        # utils/offset.py, shared with the simulation harness.
        offset_to_apply = integer_offset_for(offset, self._last_offset)

        _LOGGER.debug(
            "Offset: engine asked for %.2f°C, register holds %d°C -> writing %d°C",
            offset,
            self._last_offset,
            offset_to_apply,
        )

        # Only write if integer part changed from last written value
        if not force_write and offset_to_apply == self._last_offset:
            _LOGGER.debug(
                "Offset unchanged: engine asked for %.2f°C, register already holds %d°C",
                offset,
                self._last_offset,
            )
            return None

        # Respect the target entity's own limits when it exposes them
        # (a template number left at default min 0/max 100 would otherwise
        # reject every negative offset in a background task we never see).
        # Defensive float() - a malformed entity must never crash the write.
        try:
            entity_min = self._number_in(state, "min")
            entity_max = self._number_in(state, "max")
        except (KeyError, TypeError, ValueError):
            entity_min = entity_max = None
        if entity_min is not None and entity_max is not None:
            clamped = int(max(entity_min, min(float(offset_to_apply), entity_max)))
            if clamped != offset_to_apply:
                _LOGGER.warning(
                    "Offset %d°C outside %s range [%s, %s], clamping to %d°C - "
                    "check the number entity's min/max configuration",
                    offset_to_apply,
                    offset_entity,
                    entity_min,
                    entity_max,
                    clamped,
                )
                offset_to_apply = clamped
                if not force_write and offset_to_apply == self._last_offset:
                    return None

        # Store old value for logging before updating
        old_offset = self._last_offset

        # Write to the pump. blocking=True so handler failures (out-of-range,
        # unavailable target, cloud errors) surface here instead of being
        # swallowed in a background task while we record a phantom success.
        try:
            await self.hass.services.async_call(
                *self._offset_call(offset_entity, offset_to_apply), blocking=True
            )
            self._last_write = now
            self._last_offset = offset_to_apply

            _LOGGER.info(
                "✓ Applied offset to %s: %d°C → %d°C (engine asked for %.2f°C)",
                self.manufacturer,
                old_offset,
                offset_to_apply,
                offset,
            )
            return offset_to_apply

        except (HomeAssistantError, AttributeError, OSError, ValueError, TypeError) as err:
            _LOGGER.error("Failed to set %s offset: %s", self.manufacturer, err)
            return None

    @abstractmethod
    def _offset_call(self, entity_id: str, offset: int) -> tuple[str, str, dict[str, str | float]]:
        """The service call that writes the curve offset: domain, service, data."""

    def held_offset(self) -> int | None:
        """The curve offset the pump holds, or None when the control entity cannot be read."""
        offset_entity = self._entity_cache.get("offset")
        state = self.hass.states.get(offset_entity) if offset_entity else None
        if not state or state.state in ["unavailable", "unknown"]:
            return None
        try:
            return int(self._number_in(state))
        except (ValueError, TypeError, OverflowError):  # OverflowError: int() of "inf"
            return None

    def holds(self, offset: float) -> bool:
        """Whether the register holds what `offset` asks for: written, or nothing to write.

        False after a write that failed or was skipped, which set_curve_offset's None does not
        tell apart from a write that was not needed.
        """
        return (
            self._last_offset is not None
            and integer_offset_for(offset, self._last_offset) == self._last_offset
        )

    def hot_water_boost_is_on(self, entity_id: str, state: State | None) -> bool | None:
        """What the boost entity reads: on, off, or None when its state says neither."""
        if state is None:
            return None
        return {"on": True, "off": False}.get(state.state)

    async def switch_hot_water_boost(self, entity_id: str, on: bool) -> bool:
        """Start or stop the hot-water boost.

        Returns:
            True if the call went through, False if it failed or the entity is not there
        """
        # Home Assistant skips a missing or unavailable entity with a log line and returns, so the
        # call below would report a switch it never reached as switched.
        state = self.hass.states.get(entity_id)
        if state is None or state.state == STATE_UNAVAILABLE:
            _LOGGER.warning(
                "Temporary lux %s is %s - not switching it %s",
                entity_id,
                "missing" if state is None else "unavailable",
                "on" if on else "off",
            )
            return False

        try:
            await self.hass.services.async_call(
                *self._hot_water_boost_call(entity_id, on), blocking=True
            )
            return True

        except (HomeAssistantError, AttributeError, OSError, ValueError) as err:
            _LOGGER.error("Failed to set temporary lux to %s: %s", on, err)
            return False

    def _hot_water_boost_call(
        self, entity_id: str, on: bool
    ) -> tuple[str, str, dict[str, str | int]]:
        """The service call that starts or stops the hot-water boost: domain, service, data.

        homeassistant.turn_on and turn_off drive a lux switch and the helper that stands in for one
        (issue #18).
        """
        return "homeassistant", "turn_on" if on else "turn_off", {"entity_id": entity_id}

    async def set_enhanced_ventilation(self, enabled: bool, *, force_write: bool = False) -> bool:
        """Enable or disable enhanced ventilation for exhaust air heat pumps.

        "Increased ventilation" is a switch entity that toggles
        between normal and enhanced airflow. When enabled, the exhaust fan runs
        at higher speed to extract more heat from indoor air.

        Includes rate limiting and redundant state check to minimize API calls.

        Args:
            enabled: True to enable enhanced ventilation, False for normal
            force_write: Bypass cooldown and redundant state check when ending EffektGuard's own boost.

        Returns:
            True if ventilation was set, False if skipped/failed
        """
        # Get ventilation switch entity from cache
        ventilation_entity = self._entity_cache.get("increased_ventilation")

        if not ventilation_entity:
            _LOGGER.debug("Enhanced ventilation switch not found - exhaust air control unavailable")
            return False

        # Check entity is available and get current state
        state = self.hass.states.get(ventilation_entity)
        if not state or state.state in ["unavailable", "unknown"]:
            _LOGGER.warning(
                "Ventilation switch %s not ready (state: %s), skipping",
                ventilation_entity,
                state.state if state else "None",
            )
            return False

        # Check if already in desired state (avoid redundant API calls)
        current_is_on = state.state == "on"
        if current_is_on == enabled and not force_write:
            _LOGGER.debug(
                "Ventilation already %s, skipping redundant call",
                "ENHANCED" if enabled else "NORMAL",
            )
            return True

        # Rate limiting - minimum time between writes
        now = dt_util.utcnow()
        if (
            not force_write
            and self._last_ventilation_write
            and now - self._last_ventilation_write < timedelta(minutes=SERVICE_RATE_LIMIT_MINUTES)
        ):
            remaining = (
                timedelta(minutes=SERVICE_RATE_LIMIT_MINUTES) - (now - self._last_ventilation_write)
            ).total_seconds()
            _LOGGER.debug(
                "Ventilation rate limited, %d seconds remaining",
                int(remaining),
            )
            return False

        try:
            service = "turn_on" if enabled else "turn_off"
            await self.hass.services.async_call(
                "switch",
                service,
                {"entity_id": ventilation_entity},
                blocking=True,
            )

            self._last_ventilation_write = now
            status = "ENHANCED" if enabled else "NORMAL"
            _LOGGER.info("✓ Ventilation set to %s via %s", status, ventilation_entity)
            return True

        except (HomeAssistantError, AttributeError, OSError, ValueError, TypeError) as err:
            _LOGGER.error("Failed to set enhanced ventilation: %s", err)
            return False

    async def is_enhanced_ventilation_active(self) -> bool | None:
        """Check if enhanced ventilation is currently active.

        Returns:
            True if enhanced ventilation is on, False if normal, None if unavailable
        """
        ventilation_entity = self._entity_cache.get("increased_ventilation")

        if not ventilation_entity:
            return None

        state = self.hass.states.get(ventilation_entity)
        if state is None or state.state in ("unknown", "unavailable"):
            return None

        return state.state == "on"

    def _find_entities(self) -> None:
        """Fill the entity cache.

        Population order (first wins):
        1. Manual config-flow overrides (authoritative - issue #18 Modbus setups)
        2. Entities in the state machine that the brand knows (_keys_for).
           Scanning states (not only the registry) is REQUIRED: generic Modbus
           YAML entities without unique_id never enter the entity registry.
        3. Enabled registry entries without a state yet (integration still
           starting) - lowest priority, never beats a live entity.

        Ranks persist across passes (self._entity_ranks) so a live entity
        appearing after startup still displaces a registry-only entry.

        Matching rules:
        - Each entity can satisfy at most one key.
        - Temperature keys require device_class temperature or a °C/°F unit.
        - EffektGuard's own entities are excluded by registry platform.
        """
        self._discovery_attempts += 1
        self._cycles_since_discovery = 0

        for key, entity_id in self._manual_overrides.items():
            self._entity_cache[key] = entity_id
            self._entity_ranks[key] = PUMP_DISCOVERY_RANK_MANUAL

        ranks = self._entity_ranks
        claimed: set[str] = set(self._entity_cache.values())

        registry = er.async_get(self.hass)
        live_ids = set()

        for state in self.hass.states.async_all(("sensor", "number")):
            live_ids.add(state.entity_id)
            # Never discover our own entities (e.g. sensor.effektguard_degree_minutes
            # would match the degree_minutes patterns)
            registry_entry = registry.async_get(state.entity_id)
            if registry_entry and registry_entry.platform == DOMAIN:
                continue
            # Integration-backed entities outrank template/YAML lookalikes
            # without a registry entry (generic Modbus setups still win when
            # nothing registered matches)
            self._consider_candidate(
                state.entity_id,
                state.attributes.get("device_class"),
                state.attributes.get("unit_of_measurement"),
                (
                    PUMP_DISCOVERY_RANK_LIVE
                    if registry_entry
                    else PUMP_DISCOVERY_RANK_LIVE_UNREGISTERED
                ),
                ranks,
                claimed,
                entry=registry_entry,
            )

        for entity in registry.entities.values():
            if entity.entity_id in live_ids or entity.disabled_by is not None:
                continue
            if entity.domain not in ("sensor", "number") or entity.platform == DOMAIN:
                continue
            self._consider_candidate(
                entity.entity_id,
                entity.device_class or entity.original_device_class,
                entity.unit_of_measurement,
                PUMP_DISCOVERY_RANK_REGISTRY_ONLY,
                ranks,
                claimed,
                entry=entity,
            )

        # Discover switch entities (separate domain scan for increased_ventilation).
        # Registry entries are included so a switch platform that loads after
        # our last discovery pass is still found (its entity id is registered
        # before its state exists).
        switch_ids = [state.entity_id for state in self.hass.states.async_all("switch")]
        switch_ids += [
            entity.entity_id
            for entity in registry.entities.values()
            if entity.domain == "switch"
            and entity.disabled_by is None
            and entity.platform != DOMAIN
            and entity.entity_id not in switch_ids
        ]
        for entity_id in switch_ids:
            entity_id_lower = entity_id.lower()
            for key, patterns_list in self.switch_patterns.items():
                if (
                    key not in self._settled_keys
                    and key not in self._entity_cache
                    and any(pattern in entity_id_lower for pattern in patterns_list)
                    and not is_of_another_pump(
                        registry, self._manual_overrides.get("offset"), entity_id
                    )
                ):
                    self._entity_cache[key] = entity_id
                    _LOGGER.debug("Found %s switch %s: %s", self.manufacturer, key, entity_id)

    def _log_found_entities(self) -> None:
        """Log every entity found, with what it reads."""
        _LOGGER.info(
            "%s Entity Discovery: Found %d entities", self.manufacturer, len(self._entity_cache)
        )
        for key, entity_id in self._entity_cache.items():
            state = self.hass.states.get(entity_id)
            state_value = state.state if state else "unavailable"
            unit = state.attributes.get("unit_of_measurement", "") if state else ""
            _LOGGER.info("  %s: %s = %s %s", key, entity_id, state_value, unit)

    def _consider_candidate(
        self,
        entity_id: str,
        device_class: str | None,
        unit: str | None,
        rank: int,
        ranks: dict[str, int],
        claimed: set[str],
        *,
        entry: er.RegistryEntry | None = None,
    ) -> None:
        """Ask the brand which readings one entity can be, and cache it if it wins.

        Args:
            entity_id: Candidate entity id
            device_class: Its device class (state attribute or registry)
            unit: Its unit of measurement (state attribute or registry)
            rank: Candidate quality (lower wins; live state beats registry-only)
            ranks: Current rank per cached key (mutated)
            claimed: Entity ids already assigned to a key (mutated)
            entry: Its entity registry entry, when it has one
        """
        if entity_id in claimed:
            # Already bound to a key - refresh its rank so a registry-only
            # binding whose state has appeared becomes a live binding
            # (otherwise it stays displaceable and core_unresolved never
            # settles)
            for key, cached_id in self._entity_cache.items():
                if (
                    key not in self._settled_keys
                    and cached_id == entity_id
                    and rank < ranks.get(key, rank)
                ):
                    ranks[key] = rank
            return

        for key in self._keys_for(entity_id, entry):
            if key in PUMP_TEMPERATURE_KEYS:
                # A measurement must come from a `sensor.`, not a `number.` (a setpoint the owner
                # writes). A room-temperature setpoint is a `number.` with device_class
                # temperature in °C - matching every attribute this gate checks and the
                # `room_temperature` pattern - and binding it as the indoor measurement is silent
                # and catastrophic: the reading equals the target, so the deviation is 0.0 forever
                # and neither the comfort layer nor the 18 C safety floor ever fires. (Manual
                # overrides seed the cache directly and bypass this.)
                if not entity_id.startswith("sensor."):
                    _LOGGER.debug(
                        "Skipping %s candidate %s: a measurement must come from a sensor, and a "
                        "`number.` entity is a setpoint - something the owner writes, not "
                        "something the pump reports",
                        key,
                        entity_id,
                    )
                    continue

                # Accept if device_class is temperature OR unit is °C/°F
                # (handles Modbus sensors where only the unit is configured)
                if device_class != "temperature" and unit not in ["°C", "°F", "C", "F"]:
                    _LOGGER.debug(
                        "Skipping %s (not a temperature sensor, device_class=%s, unit=%s): %s",
                        key,
                        device_class,
                        unit,
                        entity_id,
                    )
                    continue

            # The entity belongs to this key; cache it only if it outranks the
            # current holder, then stop either way (one key per entity).
            if key in self._settled_keys or (
                key in self._entity_cache and ranks.get(key, PUMP_DISCOVERY_RANK_LIVE) <= rank
            ):
                return

            previous = self._entity_cache.get(key)
            if previous:
                claimed.discard(previous)
            self._entity_cache[key] = entity_id
            ranks[key] = rank
            claimed.add(entity_id)
            _LOGGER.debug("Found %s entity %s: %s", self.manufacturer, key, entity_id)
            return

    @abstractmethod
    def _keys_for(self, entity_id: str, entry: er.RegistryEntry | None) -> Iterable[str]:
        """The readings an entity can be, best first, by its id or its entity registry entry."""

    async def _read_degree_minutes(self) -> float | None:
        """Degree minutes: configured sensor first, then auto-discovery.

        NEVER estimated - DM is the primary thermal-debt safety signal. Guessing it would drive the
        emergency layer on fiction.
        """
        degree_minutes = None
        self._degree_minutes_source = None
        if self._degree_minutes_entity:
            degree_minutes = await self._read_entity_float(
                self._degree_minutes_entity, default=None
            )
            if degree_minutes is not None:
                self._degree_minutes_source = self._degree_minutes_entity
                _LOGGER.debug(
                    "Using configured degree minutes sensor: %s = %.1f",
                    self._degree_minutes_entity,
                    degree_minutes,
                )

        if degree_minutes is None:
            degree_minutes = await self._read_entity_float(
                self._entity_cache.get("degree_minutes"), default=None
            )
            if degree_minutes is not None:
                self._degree_minutes_source = self._entity_cache["degree_minutes"]
                _LOGGER.debug("Using auto-discovered degree minutes sensor: %.1f", degree_minutes)

        return degree_minutes

    @abstractmethod
    async def _read_compressor_activity(
        self, compressor_hz: float | None
    ) -> tuple[bool, bool | None]:
        """Whether the compressor heats the house, and whether it heats hot water.

        A hot-water run is not space heating. None for hot water when the pump cannot say: a tank
        charge then reads as space heating, so nothing may judge the compressor on it.
        """

    async def _read_entity_float(
        self,
        entity_id: str | None,
        default: float | None = None,
        *,
        check_age: bool = True,
    ) -> float | None:
        """Read float value from entity.

        Args:
            entity_id: Entity ID to read
            default: Default value if entity unavailable
            check_age: Reject a stale reading (_is_stale). Off only for the offset register - see
                get_current_state.

        Returns:
            Float value or default
        """
        if not entity_id:
            return default

        state = self.hass.states.get(entity_id)
        if not state or state.state in ["unknown", "unavailable"]:
            return default

        if check_age and self._is_stale(entity_id, state):
            return default

        try:
            value = self._number_in(state)
        except (ValueError, TypeError):
            value = math.nan
        # float() reads "nan" and "inf" too, and a NaN fails every comparison: degree minutes of NaN
        # passed each threshold check unread.
        if not math.isfinite(value):
            _LOGGER.warning("Cannot parse float from %s: %s", entity_id, state.state)
            return default

        if value in PUMP_UNKNOWN_VALUE_MARKERS:
            # s16 unknown-value marker (disconnected Modbus sensor)
            _LOGGER.debug("Ignoring unknown-value marker %s from %s", value, entity_id)
            return default

        return value

    def _number_in(self, state: State, attribute: str | None = None) -> float:
        """The number an entity holds: its state, or one of its attributes.

        The offset and its limits are read back from the control entity here, so a pump that is
        controlled by something else translates them in this one step.
        """
        return float(state.state if attribute is None else state.attributes[attribute])

    def _is_stale(self, entity_id: str, state: State) -> bool:
        """Whether a reading is too old to drive the pump on."""
        # Reject a reading older than PUMP_READING_MAX_AGE_MINUTES: an available-but-stale sensor
        # (e.g. an MQTT publisher that has stopped) is unchanged and worthless, and every other
        # check here passes it (F-015). A stale reading is a reading we do not have - it returns the
        # default, and a REQUIRED sensor coming back None raises UpdateFailed, leaving the pump on
        # its last offset. Prefer `last_reported` (bumped on every write) over `last_updated` (moves
        # only when the value changes, which a steady pump's does not). If neither is a datetime the
        # age is unknowable, so fail OPEN and use the reading - this is an extra guard, and raising
        # from the read path would be worse than the staleness it catches.
        reported = getattr(state, "last_reported", None) or getattr(state, "last_updated", None)
        if isinstance(reported, datetime):
            age = dt_util.utcnow() - reported
            if age > timedelta(minutes=PUMP_READING_MAX_AGE_MINUTES):
                _LOGGER.warning(
                    "%s last reported %.0f minutes ago (limit %d) - treating it as unread. Nothing "
                    "has confirmed this value since, and the heat pump will not be driven on it.",
                    entity_id,
                    age.total_seconds() / 60,
                    PUMP_READING_MAX_AGE_MINUTES,
                )
                return True
        return False

    def _plausible(
        self,
        value: float | None,
        minimum: float,
        maximum: float,
        description: str,
    ) -> float | None:
        """A reading outside the physically possible is not a reading. Return None.

        A value that cannot be a temperature is a missing reading wearing a number: a Modbus sensor
        missing `scale: 0.1` turns 21.3 C into 213.0 C.
        Returning None routes it exactly like a missing sensor - a required one raises UpdateFailed
        and nothing is written; an optional room sensor degrades to "no room sensor".

        Args:
            value: The reading, already converted to °C, or None.
            minimum: Lowest value this sensor could physically report.
            maximum: Highest value this sensor could physically report.
            description: Human-readable sensor name, for the log line.

        Returns:
            The value, or None when it is outside the band.
        """
        if value is None:
            return None

        if minimum <= value <= maximum:
            return value

        _LOGGER.warning(
            "%s reported %.1f°C, which is outside the possible range %.0f to %.0f°C. Treating it "
            "as unread rather than controlling the heat pump on it. %s",
            description,
            value,
            minimum,
            maximum,
            self.implausible_hint,
        )
        return None

    async def _read_temperature(
        self,
        entity_id: str | None,
        default: float | None = None,
        *,
        check_age: bool = True,
    ) -> float | None:
        """Read a temperature entity and normalise it to °C.

        Every temperature in PumpState is °C, but discovery accepts a °F entity (see
        _consider_candidate) and Home Assistant presents a temperature sensor in the user's own
        unit. Unconverted, an outdoor 32 (0 °C) was taken as +32 °C and a supply of 95 (35 °C) as
        a 95 °C flow temperature, driving weather compensation to minimum offset in midwinter.

        Args:
            entity_id: Entity to read
            default: Value to return when the entity is missing or unreadable
            check_age: Reject a stale reading (_is_stale). Off only for the user's room
                thermometers - see _calculate_multi_sensor_temperature.

        Returns:
            Temperature in °C, or `default`
        """
        if not entity_id:
            return default

        state = self.hass.states.get(entity_id)
        if not state or state.state in ["unknown", "unavailable"]:
            return default

        if check_age and self._is_stale(entity_id, state):
            return default

        try:
            value = float(state.state)
        except (ValueError, TypeError):
            value = math.nan
        # float() reads "nan" and "inf" too: not a temperature (see _read_entity_float)
        if not math.isfinite(value):
            _LOGGER.warning("Cannot parse temperature from %s: %s", entity_id, state.state)
            return default

        # The unknown-value marker is a RAW sensor value - check it before converting.
        if value in PUMP_UNKNOWN_VALUE_MARKERS:
            _LOGGER.debug("Ignoring unknown-value marker %s from %s", value, entity_id)
            return default

        unit = state.attributes.get("unit_of_measurement")
        if unit is not None and str(unit) not in TEMPERATURE_UNITS:
            _LOGGER.warning(
                "Unrecognised temperature unit %r on %s - treating %.1f as °C",
                unit,
                entity_id,
                value,
            )
        return to_celsius(value, unit)

    async def get_power_consumption(self) -> tuple[float | None, bool]:
        """Get current power consumption of heat pump.

        Tries in order:
        1. Configured power sensor (most accurate)
        2. Estimation from supply temperature (least accurate)

        Returns:
            (power in kW or None, whether that number was estimated). The estimate is useful for
            layers that only need a magnitude, and useless to anything that reports or bills
            consumption - so callers are made to see which one they got.
        """
        # Read via power_kw_from_state, the one shared helper the coordinator also uses, so both
        # agree on what an absent unit means instead of answering the same sensor 1000x apart (W/kW).
        if self._power_sensor_entity:
            power = power_kw_from_state(self.hass.states.get(self._power_sensor_entity))
            if power is not None:
                _LOGGER.debug(
                    "Using configured power sensor: %s = %.2f kW",
                    self._power_sensor_entity,
                    power,
                )
                return power, False

        # Fall back to estimation from supply temperature
        supply_temp = await self._read_temperature(self._entity_cache.get("supply_temp"))
        outdoor_temp = await self._read_temperature(self._entity_cache.get("outdoor_temp"))

        if supply_temp is not None and outdoor_temp is not None:
            estimated_power = self._estimate_power_from_temps(supply_temp, outdoor_temp)
            _LOGGER.debug("Estimating power from temperatures: %.2f kW", estimated_power)
            return estimated_power, True

        return None, False

    def pump_power_kw(self, state: PumpState) -> float | None:
        """What the pump itself draws, as it measures it, or None when it does not.

        Not power_kw: with a house meter configured that is the whole house.
        """
        return self.calculate_power_from_currents(
            state.phase1_current, state.phase2_current, state.phase3_current
        )

    def calculate_power_from_currents(
        self,
        phase1_amps: float | None,
        phase2_amps: float | None = None,
        phase3_amps: float | None = None,
        voltage_per_phase: float = PUMP_VOLTAGE_PER_PHASE,
        power_factor: float = PUMP_POWER_FACTOR,
    ) -> float | None:
        """Calculate real power consumption from phase current sensors.

        Uses the pump's built-in current sensors to calculate
        actual power consumption instead of estimating.

        Args:
            phase1_amps: Phase 1 current in Amps
            phase2_amps: Phase 2 current in Amps (may be 0 when compressor off)
            phase3_amps: Phase 3 current in Amps (may be 0 when compressor off)
            voltage_per_phase: Voltage per phase (from const.py: PUMP_VOLTAGE_PER_PHASE)
            power_factor: Motor power factor (from const.py: PUMP_POWER_FACTOR)

        Returns:
            Power consumption in kW, or None if no current data available

        Notes:
            - Power factor from const.py (conservative 0.95, real likely 0.96-0.98)
            - Formula: P = V × (I1 + I2 + I3) × cos(φ) / 1000
        """
        if phase1_amps is None:
            return None

        total_amps = phase1_amps + (phase2_amps or 0.0) + (phase3_amps or 0.0)
        power_kw = voltage_per_phase * total_amps * power_factor / 1000

        _LOGGER.debug(
            "%s 3-phase power: %.1fV × (%.1f + %.1f + %.1f)A × %.2f = %.2f kW",
            self.manufacturer,
            voltage_per_phase,
            phase1_amps,
            phase2_amps or 0.0,
            phase3_amps or 0.0,
            power_factor,
            power_kw,
        )

        return power_kw

    async def _calculate_multi_sensor_temperature(self, pump_temp: float | None) -> float | None:
        """Calculate indoor temperature from the pump's sensor + additional sensors.

        Combines the pump's own room sensor with additional room sensors for more accurate
        whole-house temperature reading.

        During startup, MQTT sensors may not be available yet. This method:
        - Logs a warning when configured sensors aren't ready
        - Uses only available sensors for calculation
        - Logs when all sensors become available

        Args:
            pump_temp: Temperature from the pump's sensor, or None when there is no room sensor.
                A placeholder must NEVER be passed here - seeding the combination with
                DEFAULT_INDOOR_TEMP would drag the combined reading toward the target and
                mask a real deviation.

        Returns:
            Combined temperature using the configured method (interquartile mean, median or
            average), or None
            when no sensor produced a usable reading.
        """
        # Start with the pump's sensor, if there is one
        temps = [pump_temp] if pump_temp is not None else []

        # Read additional sensors. _read_temperature normalises each to °C first - these
        # are arbitrary user-chosen room sensors, so a °F one is entirely plausible, and
        # the plausibility band below would otherwise reject every Fahrenheit reading.
        #
        # A room thermometer is out only when Home Assistant says so (unavailable or unknown). Most
        # report when their value changes, so half an hour of silence is a steady room, not a dead
        # sensor. Aging them out made the owner's median hop 0.3-0.6 °C each time one left and came
        # back, with no room changing (484 warnings in 16.5 hours, 2026-10-17/18). One that freezes
        # but stays available is one vote among the others.
        for entity_id in self._additional_indoor_sensors:
            temp = await self._read_temperature(entity_id, check_age=False)
            if temp is None:
                continue

            if INDOOR_SENSOR_PLAUSIBLE_MIN <= temp <= INDOOR_SENSOR_PLAUSIBLE_MAX:
                temps.append(temp)
            else:
                _LOGGER.warning(
                    "Ignoring out-of-range temperature from %s: %.1f°C (expected %.0f-%.0f°C)",
                    entity_id,
                    temp,
                    INDOOR_SENSOR_PLAUSIBLE_MIN,
                    INDOOR_SENSOR_PLAUSIBLE_MAX,
                )

        # Calculate combined temperature
        if not temps:
            # Neither the pump's sensor nor any additional one produced a reading
            return None

        if len(temps) == 1:
            return temps[0]

        # See DEFAULT_INDOOR_TEMP_METHOD: the median followed one sensor at a time and jumped.
        result = combine_room_temperatures(temps, self._indoor_temp_method)

        _LOGGER.debug(
            "Multi-sensor indoor temp: %.1f°C (%s of %d sensors: %s)",
            result,
            self._indoor_temp_method,
            len(temps),
            ", ".join(f"{t:.1f}°C" for t in temps),
        )

        return result

    def _estimate_power_from_temps(self, supply_temp: float, outdoor_temp: float) -> float:
        """Estimate heat pump power consumption from temperatures.

        Uses typical ASHP characteristics:
        - Higher flow temp = higher power
        - Lower outdoor temp = higher power
        - Typical residential heat pump: 2-8 kW range

        Args:
            supply_temp: Supply/flow temperature (°C)
            outdoor_temp: Outdoor temperature (°C)

        Returns:
            Estimated power consumption (kW)
        """
        # Base power from flow temperature (30-60°C typical range)
        # Higher flow = more power
        flow_factor = (supply_temp - 25.0) / 20.0  # 0.25 at 30°C, 1.75 at 60°C
        flow_factor = max(0.2, min(flow_factor, 2.0))

        # Outdoor temperature factor (more power needed when cold)
        # At +7°C: factor 1.0, At -20°C: factor ~2.5
        temp_factor = 1.0 + (7.0 - outdoor_temp) / 18.0
        temp_factor = max(TEMP_FACTOR_MIN, min(temp_factor, TEMP_FACTOR_MAX))

        # Base power for typical residential heat pump
        base_power = DEFAULT_BASE_POWER  # kW (typical average)

        estimated = base_power * flow_factor * temp_factor

        # Clamp to reasonable range for residential heat pumps
        return max(1.0, min(estimated, 12.0))
