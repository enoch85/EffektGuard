"""Pytest configuration for EffektGuard tests."""

import sys
import tempfile
import warnings
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

# Add custom_components to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Configure pytest-asyncio
pytest_plugins = ("pytest_asyncio",)

# Filter warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="josepy")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="acme")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="homeassistant")


@pytest.fixture(autouse=True)
def setup_frame_helper(monkeypatch):
    """Set up the frame helper for all tests."""
    from homeassistant.helpers import frame

    # Mock the report_usage function to avoid frame helper errors
    monkeypatch.setattr(frame, "report_usage", Mock())

    yield


# Common mock helper functions
def make_mock_async_all(states_by_id: dict):
    """Build a hass.states.async_all replacement honoring HA's domain filter.

    Args:
        states_by_id: Mapping of entity_id -> mock state object

    Returns:
        Callable with the same (domain_filter=None) signature as HA's
        StateMachine.async_all
    """

    def mock_async_all(domain_filter=None):
        states = list(states_by_id.values())
        if domain_filter is None:
            return states
        if isinstance(domain_filter, str):
            domain_filter = (domain_filter,)
        return [s for s in states if s.entity_id.split(".")[0] in domain_filter]

    return mock_async_all


def create_mock_hass(latitude: float = 59.3):
    """Create a properly configured mock Home Assistant instance.

    Args:
        latitude: Latitude for climate region detection

    Returns:
        Mock hass with required attributes for Store initialization
    """
    mock_hass = Mock()
    mock_hass.data = {}
    mock_hass.config.latitude = latitude
    mock_hass.config.config_dir = tempfile.mkdtemp()
    mock_hass.async_add_executor_job = AsyncMock(side_effect=lambda func, *args: func(*args))
    mock_hass.loop = Mock()  # Add loop for DataUpdateCoordinator
    mock_hass.loop.call_soon_threadsafe = Mock()
    return mock_hass


def create_mock_entry():
    """Create a properly configured mock config entry.

    Returns:
        Mock entry with proper options.get() side_effect
    """
    mock_entry = Mock()
    mock_entry.options = Mock()
    mock_entry.data = Mock()
    # Configure options.get() to return actual values with proper defaults
    mock_entry.options.get.side_effect = lambda key, default=None: {
        "dhw_morning_hour": 7,
        "dhw_evening_hour": 18,
        "enable_dhw_optimization": False,
        "enable_airflow_optimization": False,
    }.get(key, default)
    # Configure data.get() to return defaults for values not in options
    mock_entry.data.get.side_effect = lambda key, default=None: default
    return mock_entry


def create_mock_pump():
    """Create a mock NIBE adapter that gives its unit and its own power as the real one does.

    A bare MagicMock answers both with a mock, which the coordinator takes for a reading.
    """
    from custom_components.effektguard.adapters.nibe_adapter import NibeAdapter

    pump = MagicMock(compressor_unit=NibeAdapter.compressor_unit)
    pump.calculate_power_from_currents.side_effect = partial(
        NibeAdapter.calculate_power_from_currents, pump
    )
    pump.pump_power_kw.side_effect = partial(NibeAdapter.pump_power_kw, pump)
    return pump


_CELSIUS = {"unit_of_measurement": "°C"}
_PERCENT = {"unit_of_measurement": "%"}
_WATT = {"unit_of_measurement": "W", "device_class": "power"}
_ROOM_SETTING = _CELSIUS | {"min": 5.0, "max": 30.0, "step": 0.5}
# An IVT AirX 409 as bosch_buderus_heating publishes it in a Swedish Home Assistant: the unique id
# after the gateway's number, the entity (its name shortened), what it read on 25 December 2026
IVT_AIRX_409 = {
    "outdoor_temp": ("gateway:outdoor_temperature", "sensor.ute", "5.2", _CELSIUS),
    "supply_temp": ("gateway:supply_temperature", "sensor.framledning", "41.1", _CELSIUS),
    "return_temp": ("gateway:return_temperature", "sensor.retur", "38.4", _CELSIUS),
    "supply_setpoint": (
        "local_only:heatSources:currentSupplySetpoint",
        "sensor.borvarde",
        "37.0",
        _CELSIUS,
    ),
    "controller_output": (
        "local_only:signals:SRC.SystemPowerSetp",
        "sensor.effekt",
        "11",
        _PERCENT,
    ),
    "dhw_top_temp": (
        "local_only:heatSources:dhw:cylinderTemperature",
        "sensor.beredare",
        "43.5",
        _CELSIUS,
    ),
    "status": ("local_only:heatSources:hs1:refrigerant:status", "sensor.status", "heating", {}),
    "heat_demand": ("heatSources:actualHeatDemand:values", "sensor.varmebehov", "ch", {}),
    "compressor_hz": ("gateway:modulation", "sensor.modulering", "25.0", _PERCENT),
    "compressor_power": (
        "local_only:heatSources:compressor:powerElecActual",
        "sensor.kompressor",
        "962.0",
        _WATT,
    ),
    "immersion_power": (
        "local_only:heatSources:eHeater:powerElecActual",
        "sensor.tillskott",
        "0.0",
        _WATT,
    ),
    "indoor_temp": (
        "local_only:heatingCircuits:hc1:roomtemperature",
        "sensor.rum",
        "unknown",
        _CELSIUS,
    ),
    "offset": (
        "heatingCircuits:hc1:manualRoomSetpoint:control",
        "number.manuellt_borvarde",
        "20.0",
        _ROOM_SETTING,
    ),
    "operating_mode": (
        "heatingCircuits:hc1:operationMode:control",
        "select.driftlage",
        "manual",
        {},
    ),
    "hot_water_boost": ("dhwCircuits:dhw1:charge:control", "switch.extra_varmvatten", "off", {}),
}


def add_ivt(hass, *, gateway="101", local_only="local_only:", turned_off=(), **readings):
    """Add the entities of an IVT AirX 409 to Home Assistant.

    Args:
        hass: Home Assistant
        gateway: Its gateway's number
        local_only: What precedes a path that only the local access gives
        turned_off: The entities that are turned off, by their key in IVT_AIRX_409
        readings: What an entity reads instead, by the same key

    Returns:
        The entity ids, by the same key
    """
    from homeassistant.helpers import entity_registry as er

    entity_ids = {}
    for key, (path, entity_id, reads, attributes) in IVT_AIRX_409.items():
        domain, _, object_id = entity_id.partition(".")
        entity_ids[key] = (
            er.async_get(hass)
            .async_get_or_create(
                domain,
                "bosch_buderus_heating",
                f"{gateway}:{path.replace('local_only:', local_only)}",
                suggested_object_id=object_id,
                disabled_by=er.RegistryEntryDisabler.INTEGRATION if key in turned_off else None,
            )
            .entity_id
        )
        if key not in turned_off:
            hass.states.async_set(entity_ids[key], readings.get(key, reads), attributes)
    return entity_ids


def create_mock_price_analyzer():
    """Create a mock PriceAnalyzer for DHW optimizer tests.

    Returns a MagicMock that provides the find_cheapest_window method
    required by DHW optimizer for window search.

    This is the canonical mock for all DHW tests - layers are required,
    not optional.
    """
    from datetime import timedelta

    from custom_components.effektguard.optimization.price_layer import CheapestWindowResult

    mock_analyzer = Mock()

    def mock_find_cheapest_window(current_time, price_periods, duration_minutes, lookahead_hours):
        """Mock implementation that finds cheapest window."""
        from math import ceil

        if not price_periods:
            return None

        quarters_needed = ceil(duration_minutes / 15)
        end_time = current_time + timedelta(hours=lookahead_hours)

        # Filter to lookahead window
        available = [
            p for p in price_periods if p.start_time >= current_time and p.start_time < end_time
        ]

        if len(available) < quarters_needed:
            return None

        # Find cheapest continuous window
        lowest_price = None
        best_start_idx = None

        for i in range(len(available) - quarters_needed + 1):
            window = available[i : i + quarters_needed]
            avg_price = sum(p.price for p in window) / quarters_needed
            if lowest_price is None or avg_price < lowest_price:
                lowest_price = avg_price
                best_start_idx = i

        if best_start_idx is None:
            return None

        window = available[best_start_idx : best_start_idx + quarters_needed]
        return CheapestWindowResult(
            start_time=window[0].start_time,
            end_time=window[-1].start_time + timedelta(minutes=15),
            quarters=[best_start_idx + j for j in range(quarters_needed)],
            avg_price=lowest_price,
            hours_until=(window[0].start_time - current_time).total_seconds() / 3600,
        )

    def mock_calculate_lookahead_hours(heating_type, thermal_mass=1.0, next_demand_hours=None):
        """Mock implementation for lookahead calculation."""
        if heating_type == "dhw":
            if next_demand_hours is not None:
                return max(1.0, min(next_demand_hours, 24.0))
            return 24.0
        return 4.0 * thermal_mass  # space heating

    mock_analyzer.find_cheapest_window.side_effect = mock_find_cheapest_window
    mock_analyzer.calculate_lookahead_hours.side_effect = mock_calculate_lookahead_hours
    return mock_analyzer


@pytest.fixture
def mock_price_analyzer():
    """Pytest fixture for mock price analyzer."""
    return create_mock_price_analyzer()
