"""IVT adapter for an air/water pump behind a Bosch K 40 gateway.

It reads and writes the entities of the custom integration bosch_buderus_heating. The pump offers
neither a curve offset nor degree minutes:
- an offset is written as the room setting of the pump's manual mode, around the base setting that
  the owner gives for offset 0;
- degree minutes are computed from the output of the pump's own controller.
Both figures are measured: see THE IVT in const.py.
"""

import logging
import math
from time import monotonic
from typing import TYPE_CHECKING

from homeassistant.const import PERCENTAGE, STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTemperature
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import entity_registry as er
from homeassistant.util.unit_conversion import TemperatureConverter

from ..const import (
    CONF_BASE_ROOM_SETPOINT,
    IVT_CHANGING_OVER,
    IVT_CONTROLS,
    IVT_HOT_WATER,
    IVT_JUMP_DM,
    IVT_JUMP_LASTS_MINUTES,
    IVT_LOCAL_ONLY,
    IVT_MODE_MANUAL,
    IVT_OUTPUT_PER_DEGREE,
    IVT_OUTPUT_PER_DEGREE_MINUTE,
    IVT_PLATFORM,
    IVT_REQUIRED,
    IVT_ROOM_DEGREES_PER_OFFSET,
    IVT_ROOM_SETTING_STEP,
    IVT_ROOM_SETTING_SUFFIX,
    IVT_SENSORS,
    IVT_SPEED_MAX_PCT,
    IVT_STATUS_ACTIVITY,
    IVT_TARGET_ROUNDING_C,
    PUMP_READING_MAX_AGE_MINUTES,
    PUMP_WATER_PLAUSIBLE_MAX,
    PUMP_WATER_PLAUSIBLE_MIN,
)
from ..utils.power import POWER_UNIT_FACTORS_KW
from .base import PumpAdapter, PumpState

if TYPE_CHECKING:
    from ..models.types import AdapterConfigDict

_LOGGER = logging.getLogger(__name__)


def _is_room_setting(entry: er.RegistryEntry | None) -> bool:
    """Whether an entity is the room setting that EffektGuard controls the pump by."""
    return (
        entry is not None
        and entry.platform == IVT_PLATFORM
        and entry.unique_id.endswith(IVT_ROOM_SETTING_SUFFIX)
    )


def _unit(state: State) -> str:
    """The unit in which Home Assistant shows a room setting and its limits, and takes a new one."""
    return state.attributes.get("unit_of_measurement", UnitOfTemperature.CELSIUS)


def room_settings(hass: HomeAssistant) -> dict[str, float]:
    """The room settings that can be read now, one per heating circuit, and what they read in °C."""
    settings = {}
    for entry in filter(_is_room_setting, er.async_get(hass).entities.values()):
        state = hass.states.get(entry.entity_id)
        if state and state.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN):
            setting = TemperatureConverter.convert(
                float(state.state), _unit(state), UnitOfTemperature.CELSIUS
            )
            settings[entry.entity_id] = round(setting, 1)  # 68.9 °F is 20.500000000000004 °C
    return dict(sorted(settings.items()))


def ivt_entities(hass: HomeAssistant, room_setting: str) -> dict[str, er.RegistryEntry]:
    """The entities of the pump and the circuit that a room setting belongs to, by what they are.

    By unique id only: names and entity ids follow Home Assistant's language. One that is turned
    off is here too, so that it can be named.
    """
    registry = er.async_get(hass)
    entry = registry.async_get(room_setting)
    if not _is_room_setting(entry):
        return {}
    gateway, _, circuit = entry.unique_id.removesuffix(IVT_ROOM_SETTING_SUFFIX).partition(":")
    keys = {
        f"{gateway}:{access}{path.format(circuit=circuit)}": key
        for key, path in (IVT_SENSORS | IVT_CONTROLS).items()
        for access in ("", IVT_LOCAL_ONLY)
    }
    return {
        keys[entity.unique_id]: entity
        for entity in registry.entities.values()
        if entity.platform == IVT_PLATFORM and entity.unique_id in keys
    }


def missing_entities(entities: dict[str, er.RegistryEntry]) -> list[str]:
    """The required entities that are turned off or not there yet, by entity id or by path."""
    paths = IVT_SENSORS | IVT_CONTROLS
    return [
        entities[key].entity_id if key in entities else paths[key].format(circuit="heatingCircuits")
        for key in IVT_REQUIRED
        if key not in entities or entities[key].disabled
    ]


class IvtAdapter(PumpAdapter):
    """Adapter for the entities of bosch_buderus_heating."""

    manufacturer = "IVT"
    compressor_unit = PERCENTAGE
    sources = IVT_PLATFORM
    sensor_names = {
        "outdoor_temp": "T1",
        "supply_temp": "T0",
        "indoor_temp": "room unit",
        "return_temp": "TC0",
        "dhw_top_temp": "TW1",
        "dhw_charging_temp": "TW1",
        "pump_power": "power readings",
    }
    implausible_hint = "Check the reading in the integration Bosch/Buderus Home Comfort."
    power_hint = "power readings of the compressor and the electric heater"
    tank_hint = "the tank's sensor (turned off when the integration adds it)"
    boost_hint = "Choose the integration's switch for extra hot water under Reconfigure."
    # Owner's manual 6721825135 (2022/01), table 10
    hygiene_hint = (
        "The pump's own thermal disinfection (menu Autom. term. desinfekt.) runs weekly or daily "
        "once its start is set to Auto - check that it is."
    )
    core_keys = tuple(IVT_SENSORS)
    late_keys = ()

    def __init__(self, hass: HomeAssistant, config: "AdapterConfigDict"):
        """Initialize the IVT adapter.

        Args:
            hass: Home Assistant instance
            config: Configuration dictionary with entity IDs and the base room setting
        """
        super().__init__(hass, config)
        self._base_setting = config[CONF_BASE_ROOM_SETPOINT]
        self._entities: dict[str, er.RegistryEntry] = {}
        self._left_manual = False
        # The last degree minutes: when they were read, when they were last carried on, target minus
        # supply then, and the value; and the jump away from them that is not believed yet: since
        # when, and to what (inf: none).
        # All times are minutes of monotonic(), which does not move when the clock is set
        self._last_debt = (-math.inf, -math.inf, 0.0, 0.0)
        self._jump = (0.0, math.inf)

    async def get_current_state(self) -> PumpState:
        """Read the pump's state, and say it when the pump ignores the room setting."""
        state = await super().get_current_state()
        state.compressor_hz_max = IVT_SPEED_MAX_PCT
        state.supply_target = await self._read_supply_target()
        self._check_operating_mode()
        return state

    def _check_operating_mode(self) -> None:
        """Warn once when the pump leaves manual mode: its room setting stays writable."""
        # A setting is reported when it changes, so its age says nothing
        mode = self._word("operating_mode", check_age=False)
        left_manual = mode not in (None, IVT_MODE_MANUAL)
        if left_manual and not self._left_manual:
            _LOGGER.warning(
                "%s is %s: the pump ignores the room setting that EffektGuard writes until it is "
                "%s again",
                self._entities["operating_mode"].entity_id,
                mode,
                IVT_MODE_MANUAL,
            )
        self._left_manual = left_manual

    def _find_entities(self) -> None:
        """Find the entities of the pump whose room setting was picked."""
        self._entities = ivt_entities(self.hass, self._manual_overrides["offset"])
        super()._find_entities()

    def _log_found_entities(self) -> None:
        """Log every entity found, and the required ones that are missing."""
        super()._log_found_entities()
        if missing := missing_entities(self._entities):
            _LOGGER.error(
                "EffektGuard needs these entities of %s, which are turned off or missing: %s",
                IVT_PLATFORM,
                ", ".join(missing),
            )

    def _keys_for(self, entity_id: str, entry: er.RegistryEntry | None) -> list[str]:
        """What the entity is, by its unique id (ivt_entities)."""
        return [key for key, found in self._entities.items() if found.entity_id == entity_id]

    def _word(self, key: str, *, check_age: bool = True) -> str | None:
        """The word that an entity reads, or None when it is not there, unread or stale."""
        entry = self._entities.get(key)
        state = self.hass.states.get(entry.entity_id) if entry else None
        if (
            state is None
            or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN)
            or (check_age and self._is_stale(entry.entity_id, state))
        ):
            return None
        return state.state

    async def _read_supply_target(self) -> float | None:
        """The supply that the pump aims at, when it can be one."""
        return self._plausible(
            await self._read_temperature(self._entity_cache.get("supply_setpoint")),
            PUMP_WATER_PLAUSIBLE_MIN,
            PUMP_WATER_PLAUSIBLE_MAX,
            "target supply temperature",
        )

    async def _read_degree_minutes(self) -> float | None:
        """The sensor that the owner picked, else the debt in the pump controller's output.

        While the pump changes over (IVT_CHANGING_OVER) its output does not say it, and a jump is
        not believed at once (IVT_JUMP_DM). The last reading goes on then, unless it is stale, as
        degree minutes are defined: every minute by target minus supply, the mean of both readings.
        A jump down is not believed while the supply is over its target, where no heat is missing:
        the last value stays. Only what the output says counts as read.
        """
        degree_minutes = await super()._read_degree_minutes()
        if degree_minutes is not None:
            return degree_minutes
        target = await self._read_supply_target()
        supply = await self._read_temperature(self._entity_cache.get("supply_temp"))
        output = await self._read_entity_float(self._entity_cache.get("controller_output"))
        status, heat_demand = self._word("status"), self._word("heat_demand")
        # On hot water only the heat demand says whether the pump changes over
        if None in (target, supply, output, status) or (
            status == IVT_HOT_WATER and heat_demand is None
        ):
            return None
        now, short = monotonic() / 60, target - supply
        read_at, then, short_then, last = self._last_debt
        fresh = now - read_at <= PUMP_READING_MAX_AGE_MINUTES
        changing_over = (status, heat_demand) == IVT_CHANGING_OVER
        if changing_over and not fresh:
            return None
        goes_on = last - (short_then + short) / 2 * (now - then)
        degree_minutes = (IVT_OUTPUT_PER_DEGREE * short - output) / IVT_OUTPUT_PER_DEGREE_MINUTE
        falls = fresh and short < -IVT_TARGET_ROUNDING_C and degree_minutes < goes_on - IVT_JUMP_DM
        jumps = (
            fresh and not (falls or changing_over) and abs(degree_minutes - goes_on) > IVT_JUMP_DM
        )
        since, jumped_to = self._jump
        if abs(degree_minutes - jumped_to) > IVT_JUMP_DM:  # Not the jump that waits already
            since, jumped_to = now, degree_minutes
        waits = jumps and now - since < IVT_JUMP_LASTS_MINUTES
        self._jump = (since, jumped_to if waits else math.inf)
        if changing_over or waits:
            degree_minutes = goes_on
        elif falls and degree_minutes < last:
            degree_minutes = last
        else:
            read_at = now
        self._last_debt = (read_at, now, short, degree_minutes)
        return round(degree_minutes)  # No decimals: one percent of the output is about 7 of them

    async def _read_compressor_activity(
        self, compressor_hz: float | None
    ) -> tuple[bool, bool | None]:
        """The status word says it."""
        return IVT_STATUS_ACTIVITY.get(self._word("status"), (False, None))

    def _offset_call(self, entity_id: str, offset: int) -> tuple[str, str, dict[str, str | float]]:
        """An offset is a room setting around the base, in the steps that the pump takes."""
        setting = self._base_setting + offset * IVT_ROOM_DEGREES_PER_OFFSET
        value = round(setting / IVT_ROOM_SETTING_STEP) * IVT_ROOM_SETTING_STEP
        unit = _unit(self.hass.states.get(entity_id))
        value = TemperatureConverter.convert(value, UnitOfTemperature.CELSIUS, unit)
        return "number", "set_value", {"entity_id": entity_id, "value": value}

    def _number_in(self, state: State, attribute: str | None = None) -> float:
        """The room setting and its limits as offsets, a power in kW, anything else as it is."""
        number = super()._number_in(state, attribute)
        if state.entity_id == self._entity_cache.get("offset"):
            setting = TemperatureConverter.convert(number, _unit(state), UnitOfTemperature.CELSIUS)
            offset = (setting - self._base_setting) / IVT_ROOM_DEGREES_PER_OFFSET
            return offset if attribute else round(offset, 0)
        return number * POWER_UNIT_FACTORS_KW.get(state.attributes.get("unit_of_measurement"), 1)

    async def get_power_consumption(self) -> tuple[float | None, bool]:
        """What the pump measures itself, compressor and heater. Never the house's meter."""
        compressor = await self._read_entity_float(self._entity_cache.get("compressor_power"))
        heater = await self._read_entity_float(self._entity_cache.get("immersion_power"))
        if compressor is None or heater is None:
            return None, False
        return compressor + heater, False

    def pump_power_kw(self, state: PumpState) -> float | None:
        """The same measurement."""
        return state.power_kw
