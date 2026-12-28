"""NIBE adapter for reading heat pump state from Home Assistant entities.

This adapter reads NIBE heat pump data from existing Home Assistant entities.
It never calls external APIs. Supported sources (issue #18):
- myuplink (cloud): writable parameters are NUMBER entities
- nibe_heatpump (local NibeGW/Modbus): entity ids embed register numbers,
  writable coils are NUMBER entities
- generic modbus YAML sensors + template numbers wrapping modbus.write_register

Entities are found via manual config-flow overrides first (authoritative),
then name-pattern discovery over the state machine and entity registry
(NIBE_DISCOVERY_PATTERNS in const.py).

Data read includes:
- Indoor temperature (BT50 or room sensor)
- Outdoor temperature (BT1)
- Supply temperature (BT2/BT25, BT63 on MyUplink F750)
- Return temperature (BT3)
- Degree minutes (GM/DM)
- Current heating curve offset
- Compressor status
- Priority (43086): whether the compressor serves the hot-water tank
- Immersion heater power (43084 F-series, 31028 S-series): where the immersion heater starts
"""

import logging
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

from homeassistant.const import UnitOfFrequency
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import entity_registry as er
from homeassistant.util import slugify

from ..const import (
    CONF_NIBE_ENTITY,
    DHW_LEGIONELLA_MAX_DAYS,
    NIBE_COMPRESSOR_ACTIVE_HZ_THRESHOLD,
    NIBE_DISCOVERY_CORE_KEYS,
    NIBE_DISCOVERY_EXCLUDE,
    NIBE_DISCOVERY_LATE_KEYS,
    NIBE_DISCOVERY_PATTERNS,
    NIBE_HEATPUMP_EXCLUDE,
    NIBE_DEGREE_MINUTES_TITLES,
    NIBE_DEVICE_PLATFORMS,
    NIBE_HEATPUMP_PLATFORM,
    NIBE_MORE_HOT_WATER_OFF,
    NIBE_MORE_HOT_WATER_ON,
    NIBE_OFFSET_CIRCUIT_PATTERN,
    NIBE_PRIO_HEATING_STATES,
    NIBE_PRIO_HOT_WATER_STATES,
    NIBE_PRIO_OFF_STATES,
    NIBE_STATUS_ACTIVE_STATES,
    NIBE_SWITCH_DISCOVERY_PATTERNS,
)
from .base import PumpAdapter, is_of_another_pump

if TYPE_CHECKING:
    from ..models.types import AdapterConfigDict

_LOGGER = logging.getLogger(__name__)


def _names(text: str, pattern: str) -> bool:
    """Whether a name holds a discovery pattern as a whole word or number.

    A pattern that begins with a letter or digit does not match inside a longer word or number
    ("eq1" is not in "freq1", "40004" not in "140004"), and one that ends in a digit does not run
    on into another digit ("_bt1" is BT1, not BT10, brine in; "_bt6" is not BT61).
    """
    start = text.find(pattern)
    while start != -1:
        end = start + len(pattern)
        starts_inside = pattern[0].isalnum() and start > 0 and text[start - 1].isalnum()
        runs_on = pattern[-1].isdigit() and end < len(text) and text[end].isdigit()
        if not (starts_inside or runs_on):
            return True
        start = text.find(pattern, start + 1)
    return False


def _circuit_of(name: str) -> int | None:
    """The climate system an offset's name gives ("heat_offset_s2" is 2)."""
    match = re.search(NIBE_OFFSET_CIRCUIT_PATTERN, name)
    return int(match.group(1)) if match else None


class NibeAdapter(PumpAdapter):
    """Adapter for reading NIBE Myuplink entities."""

    manufacturer = "NIBE"
    compressor_unit = UnitOfFrequency.HERTZ
    sources = "myuplink / nibe_heatpump / modbus"
    sensor_names = {
        "outdoor_temp": "BT1",
        "supply_temp": "BT2/BT25/BT63",
        "indoor_temp": "BT50",
        "return_temp": "BT3",
        "dhw_top_temp": "BT7",
        "dhw_charging_temp": "BT6",
        "phase_currents": "BE",
        "pump_power": "phase currents",
    }
    implausible_hint = (
        "NIBE's Modbus registers hold DECI-degrees: if you configured this sensor by hand, check "
        "it has `scale: 0.1`."
    )
    power_hint = "phase current sensors (BE1/BE2/BE3)"
    tank_hint = "the BT7/40013 sensor (enable the entity in nibe_heatpump/MyUplink)"
    boost_hint = (
        "MyUplink provides a temporary-lux switch on F-series pumps (parameter 50004), and a "
        "generic Modbus switch on register 48132 works too; nibe_heatpump exposes 48132 as a "
        "select on F-series, SMO and VVM pumps, which needs an input_boolean helper bridge, and "
        "More hot water (40698) as a number on the S-series. Choose the switch, the helper or the "
        "number under Reconfigure."
    )
    hygiene_hint = (
        "NIBE's periodic increase (menu 2.9.1 on F-series, 2.4 on S-series) normally runs every "
        f"{DHW_LEGIONELLA_MAX_DAYS:.0f} days and is enabled from the factory - check that it is "
        "still activated on the pump."
    )
    core_keys = NIBE_DISCOVERY_CORE_KEYS
    late_keys = NIBE_DISCOVERY_LATE_KEYS
    switch_patterns = NIBE_SWITCH_DISCOVERY_PATTERNS

    def __init__(self, hass: HomeAssistant, config: "AdapterConfigDict"):
        """Initialize NIBE adapter.

        Args:
            hass: Home Assistant instance
            config: Configuration dictionary with entity IDs
        """
        super().__init__(hass, config)
        # The climate system whose offset was picked, when its name gives one (nibe_heatpump's
        # "Heat Offset S2", "Heating offset climate system 2"); discovery reads it again from the
        # registry. Another circuit's sensors stay out of discovery only while it is climate system
        # 1's, or unnamed.
        self._offset_circuit = _circuit_of(str(config.get(CONF_NIBE_ENTITY) or "").lower())
        self._other_unit_seen = False
        self._warned: set[str] = set()

    def _find_entities(self) -> None:
        """Find the entities of the climate system whose offset was picked."""
        self._other_unit_seen = False
        registry = er.async_get(self.hass)

        # The offset's circuit, from its registry name first: a renamed one keeps "Heat Offset S2"
        offset_id = self._manual_overrides.get("offset")
        offset_name = (
            getattr(registry.async_get(offset_id), "original_name", None) if offset_id else None
        )
        circuit = _circuit_of(slugify(offset_name)) if isinstance(offset_name, str) else None
        self._offset_circuit = circuit or _circuit_of(str(offset_id or "").lower())

        super()._find_entities()

        # Said once, when first seen, whether or not a binding changed
        if self._other_unit_seen and "other_unit" not in self._warned:
            self._warned.add("other_unit")
            _LOGGER.warning(
                "Entities of outdoor units 2-8 (EB102-EB108) or an S135 module are turned on: "
                "EffektGuard reads the first outdoor unit, EB101, only"
            )
        if self._offset_circuit not in (None, 1) and "offset_circuit" not in self._warned:
            self._warned.add("offset_circuit")
            _LOGGER.warning(
                "The offset entity %s is climate system %d's. EffektGuard cannot tell which supply "
                "and room temperature belong to that circuit: pick them under Reconfigure",
                offset_id,
                self._offset_circuit,
            )

    def _log_found_entities(self) -> None:
        """Log every entity found, and the sensors that are missing."""
        super()._log_found_entities()

        # Warn if sensors are missing.
        # Indoor is OPTIONAL (a system without a room sensor runs on DM + the heating
        # curve); the others are REQUIRED and get_current_state() refuses to run without
        # them rather than substituting a plausible constant.
        if "indoor_temp" not in self._entity_cache:
            _LOGGER.info(
                "No indoor temperature sensor (BT50) found. Comfort-based layers will "
                "abstain; optimization continues on degree minutes and the heating curve. "
                "Set the indoor temperature override in options if you do have one."
            )
        if "outdoor_temp" not in self._entity_cache:
            _LOGGER.error(
                "No outdoor temperature sensor (BT1) found - EffektGuard cannot optimize "
                "without it. Looking for entities with: bt1, outdoor_temp, or 40004."
            )
        if "supply_temp" not in self._entity_cache:
            _LOGGER.error(
                "No supply/flow temperature sensor (BT2/BT25/BT63) found - EffektGuard cannot "
                "optimize without it. Looking for: bt25, bt63, supply_temp, 40008, 40071."
            )
        if "degree_minutes" not in self._entity_cache and not self._degree_minutes_entity:
            _LOGGER.error(
                "No degree minutes sensor found - EffektGuard cannot protect against "
                "thermal debt without it and will not control the pump. Looking for: "
                "degree_minutes, gradminuter, 40940, 43005. Set the degree-minutes entity "
                "override in options if your sensor is named differently."
            )

    def _keys_for(self, entity_id: str, entry: er.RegistryEntry | None) -> Iterator[str]:
        """Match one entity's name against the pattern table.

        - Keys are tried in NIBE_DISCOVERY_PATTERNS dict order: specific keys are ordered before
          broader ones.
        - A pattern matches a whole word or number only ("_bt1" is not BT10, "eq1" not "freq1").
        - On nibe_heatpump, another climate system, another outdoor unit, a cooling sensor or a
          setting that merely contains "prio" never matches (NIBE_HEATPUMP_EXCLUDE, by the
          coil's own name).
        - The offset key requires a number entity (write path uses
          number.set_value; a read-only Modbus offset sensor must never win).
        """
        entity_id_lower = entity_id.lower()
        if any(_names(entity_id_lower, excluded) for excluded in NIBE_DISCOVERY_EXCLUDE):
            return
        offset = self._manual_overrides.get("offset")
        registry = er.async_get(self.hass)
        if is_of_another_pump(registry, offset, entity_id):
            return
        if entry and entry.platform == NIBE_HEATPUMP_PLATFORM:
            name = entry.original_name
            own = (
                slugify(name)
                if isinstance(name, str) and name
                else entity_id_lower.partition(".")[2]
            )
            for family, words in NIBE_HEATPUMP_EXCLUDE.items():
                if family == "other_circuit" and self._offset_circuit not in (None, 1):
                    continue
                if any(_names(own, word) for word in words):
                    self._other_unit_seen |= family == "other_unit"
                    return
        picked = registry.async_get(offset or "")
        if (
            entry
            and picked
            and picked.platform == entry.platform
            and entry.platform in NIBE_DEVICE_PLATFORMS
            and str(entry.original_name).lower().startswith(NIBE_DEGREE_MINUTES_TITLES)
        ):
            yield "degree_minutes"  # Of the picked pump, whatever its entity id is
            return

        for key, patterns_list in NIBE_DISCOVERY_PATTERNS.items():
            if not any(_names(entity_id_lower, pattern) for pattern in patterns_list):
                continue

            if key == "offset" and not entity_id.startswith("number."):
                # Write path calls number.set_value - a sensor can never work
                _LOGGER.debug("Skipping offset candidate %s (not a number entity)", entity_id)
                continue
            yield key

    async def _read_compressor_activity(
        self, compressor_hz: float | None
    ) -> tuple[bool, bool | None]:
        """Read the compressor's status and the pump's priority."""
        # Read compressor status
        is_heating = await self._read_entity_bool(
            self._entity_cache.get("compressor_status"), default=False
        )

        # Priority (register 43086) is the one NIBE signal of what the compressor serves:
        # nibe_heatpump reports the compressor "Running" during DHW production, and no NIBE
        # integration publishes a separate hot-water status. A name match on "hot_water" finds
        # settings and counters instead - on a MyUplink F750 the comfort mode, the hot-water
        # hours - so none is read as one. None when the priority cannot say: a tank charge then
        # reads as space heating, so nothing may judge the compressor on it. Off says it: no charge.
        prio = self._read_prio_state()
        is_hot_water = {"hot_water": True, "heating": False, "off": False}.get(prio)

        # Derive heating activity from compressor frequency when the status
        # entity is missing or unparseable (raw Modbus 43427 is a numeric enum
        # that _read_entity_bool cannot interpret). A DHW-only run also spins
        # the compressor, so hot-water production must not count as heating.
        if not is_heating and not is_hot_water and compressor_hz is not None:
            is_heating = compressor_hz > NIBE_COMPRESSOR_ACTIVE_HZ_THRESHOLD

        # Final priority override: whatever the status entities claimed, a
        # hot-water-priority compressor run is not space heating
        if prio == "hot_water":
            is_heating = False

        return is_heating, is_hot_water

    async def _read_entity_bool(
        self,
        entity_id: str | None,
        default: bool = False,
    ) -> bool:
        """Read boolean value from entity.

        Args:
            entity_id: Entity ID to read
            default: Default value if entity unavailable

        Returns:
            Boolean value or default
        """
        if not entity_id:
            return default

        state = self.hass.states.get(entity_id)
        if not state or state.state in ["unknown", "unavailable"]:
            return default

        # Lowercase comparison covers on/off switches plus mapped coil states
        # from nibe_heatpump/myuplink ("Running", "Starting")
        return state.state.lower() in NIBE_STATUS_ACTIVE_STATES

    def _read_prio_state(self) -> str | None:
        """Read the pump priority (register 43086) and classify it.

        Covers nibe_heatpump mapped strings ("Hot Water", "Heat"), raw Modbus
        numbers (20, 30), and MyUplink enum text ("Hot water", "Heating"). An
        unrecognised value is "other" and an unavailable one None; neither
        overrides the compressor-status read (MyUplink priority ids/texts are
        not fully documented).

        Returns:
            "hot_water", "heating", "off", "other", or None when unavailable/unknown
        """
        prio_entity = self._entity_cache.get("prio")
        if not prio_entity:
            return None

        state = self.hass.states.get(prio_entity)
        if not state or state.state in ["unknown", "unavailable"]:
            return None

        prio_lower = state.state.lower()
        if prio_lower in NIBE_PRIO_HOT_WATER_STATES:
            return "hot_water"
        if prio_lower in NIBE_PRIO_HEATING_STATES:
            return "heating"
        if prio_lower in NIBE_PRIO_OFF_STATES:
            return "off"
        return "other"

    def _offset_call(self, entity_id: str, offset: int) -> tuple[str, str, dict[str, str | float]]:
        """The offset register (47011 on the F-series) takes the offset itself, whole degrees only.

        The target must be a writable number entity: a MyUplink offset
        number (cloud writes may require a valid myUplink subscription), a
        nibe_heatpump number (e.g. number.heat_offset_s1_47011), or a
        template number wrapping modbus.write_register.
        """
        return "number", "set_value", {"entity_id": entity_id, "value": offset}

    def hot_water_boost_is_on(self, entity_id: str, state: State | None) -> bool | None:
        """What the boost entity reads: on, off, or None when its state says neither.

        A lux switch or a helper reads on or off. An S-series' More hot water is a number, read as
        on at the value that started it and off at the value that stopped it (const.py, with the
        source).
        """
        if state is None or not entity_id.startswith("number."):
            return super().hot_water_boost_is_on(entity_id, state)
        try:
            value = float(state.state)
        except ValueError:
            return None
        return {NIBE_MORE_HOT_WATER_ON: True, NIBE_MORE_HOT_WATER_OFF: False}.get(value)

    def _hot_water_boost_call(
        self, entity_id: str, on: bool
    ) -> tuple[str, str, dict[str, str | int]]:
        """An S-series' More hot water is a number and takes a value."""
        if entity_id.startswith("number."):
            value = NIBE_MORE_HOT_WATER_ON if on else NIBE_MORE_HOT_WATER_OFF
            return "number", "set_value", {"entity_id": entity_id, "value": value}
        return super()._hot_water_boost_call(entity_id, on)
