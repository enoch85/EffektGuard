"""Shared types for learning and prediction modules.

Dataclasses used across adaptive learning, thermal prediction, and weather learning.
Keeps type definitions centralized and consistent.
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class AdaptiveThermalObservation:
    """One hourly observation of the house."""

    timestamp: datetime
    indoor_temp: float
    outdoor_temp: float
    heating_offset: float  # The register at the observation: one reading
    time_delta_hours: float  # Hours since last observation
    # Time-weighted mean of the offset the pump held over the interval that ENDS at this
    # observation, from the register as read on every control cycle. None when that interval was
    # not followed from end to end, and for an observation stored before this field existed:
    # heating_offset is one reading at one instant and is never taken for what the pump held.
    applied_offset_mean: float | None = None


@dataclass(frozen=True)
class RoomForecast:
    """The room some hours ahead, fitted on the earlier half of the history, scored on the later.

    The room's change is a constant plus a share of the room now, of the mean outdoor temperature
    over the hours ahead and of the mean offset the pump holds over them. The constant holds the
    pump's own curve and the house's free heat: offset 0 is the curve, not no heat.
    """

    hours: int
    coefficients: tuple[float, float, float, float]  # constant, room, mean outdoor, mean offset
    skill: float  # share of "the room stays as it is"'s squared error removed, on the later half
    max_error: float  # °C, the largest miss on the later half
    room_range: tuple[float, float]
    outdoor_range: tuple[float, float]
    offset_range: tuple[float, float]

    def room_after(self, room: float, outdoor: float, offset: float) -> float | None:
        """The room after `hours`, or None for a room, a weather or an offset the fit never saw."""
        inputs = (room, outdoor, offset)
        ranges = (self.room_range, self.outdoor_range, self.offset_range)
        if not all(low <= value <= high for value, (low, high) in zip(inputs, ranges)):
            return None
        return room + sum(c * x for c, x in zip(self.coefficients, (1.0, *inputs)))


@dataclass
class ThermalSnapshot:
    """Snapshot of thermal state at a point in time."""

    timestamp: datetime
    indoor_temp: float
    outdoor_temp: float
    heating_offset: float
    flow_temp: float
    degree_minutes: float
    # False when the room reading was the adapter's placeholder (no room sensor), not a measurement
    indoor_measured: bool = True


@dataclass
class WeatherPattern:
    """Historical weather pattern for a time period."""

    date: datetime
    avg_temp: float
    min_temp: float
    max_temp: float
    temp_range: float  # max - min
    volatility: float  # Standard deviation
    year: int


@dataclass
class WeatherExpectation:
    """Expected typical weather for a time period."""

    period_key: str  # e.g., "1-2" for January week 2
    typical_low: float  # 25th percentile
    typical_avg: float  # Median
    typical_high: float  # 75th percentile
    confidence: float  # 0-1 based on historical data consistency
    years_of_data: int


@dataclass
class UnusualWeatherAlert:
    """Alert for unusual weather pattern detection."""

    is_unusual: bool
    severity: str  # "normal", "unusual", "extreme"
    forecast_temps: list[float]
    deviation_from_typical: float  # °C difference from typical
    recommendation: str  # e.g., "aggressive pre-heating recommended"
