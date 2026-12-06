"""The room's and the outdoor's measured trends, and the learned pre-heat.

- Tracks 24 hours of thermal state, one snapshot per control cycle
- Reads the room's and the outdoor's trend from it
- Learned pre-heat: raises ahead of a room that a proven forecast puts under its target
"""

import logging
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import TypedDict

import numpy as np
from homeassistant.util import dt as dt_util

from ..const import (
    LAYER_WEIGHT_PREDICTION,
    LEARNING_CONFIDENCE_THRESHOLD,
    PREDICTION_COMFORT_THRESHOLD_COLD,
    PREDICTION_COMFORT_THRESHOLD_EXTREME_COLD,
    PREDICTION_COMFORT_THRESHOLD_MILD,
    PREDICTION_OUTDOOR_COLD,
    PREDICTION_OUTDOOR_EXTREME_COLD,
    PREDICTION_PREHEAT_MAX_COLD,
    PREDICTION_PREHEAT_MAX_EXTREME_COLD,
    PREDICTION_PREHEAT_MAX_MILD,
    PREDICTION_MAX_MISSED_CYCLES,
    SAMPLES_PER_HOUR,
    LEARNING_OBSERVATION_INTERVAL_MINUTES,
    PREDICTION_MAX_SAMPLE_GAP_MINUTES,
)
from ..utils.time_utils import control_cycle, seconds_between
from .learning_types import ThermalSnapshot

_LOGGER = logging.getLogger(__name__)


class ThermalTrendDict(TypedDict):
    """Temperature trend analysis result."""

    trend: str  # "rising", "falling", "stable", "unknown"
    rate_per_hour: float
    confidence: float
    samples: int


class OutdoorTrendDict(TypedDict):
    """Outdoor temperature trend from BT1 sensor."""

    trend: str  # "warming", "cooling", "stable", "unknown"
    rate_per_hour: float
    confidence: float
    samples: int
    temp_change_last_2h: float


class ThermalSnapshotDict(TypedDict):
    """Dictionary representation of a ThermalSnapshot for serialization."""

    timestamp: str  # ISO format
    indoor_temp: float
    outdoor_temp: float
    heating_offset: float
    flow_temp: float
    degree_minutes: float
    indoor_measured: bool


class PredictorStateDict(TypedDict):
    """Serialized predictor state for persistence."""

    lookback_hours: int
    state_history: list[ThermalSnapshotDict]


@dataclass
class PredictionLayerDecision:
    """Decision from the learned pre-heat layer."""

    name: str
    offset: float
    weight: float
    reason: str


class ThermalStatePredictor:
    """The last day of thermal state, its trends, and the learned pre-heat layer."""

    def __init__(self, lookback_hours: int = 24):
        """Initialize thermal state predictor.

        Args:
            lookback_hours: Hours of history to maintain (default 24)
        """
        self.lookback_hours = lookback_hours
        self.state_history: deque[ThermalSnapshot] = deque(
            maxlen=int(lookback_hours * SAMPLES_PER_HOUR) + 1 + PREDICTION_MAX_MISSED_CYCLES
        )

    def record_state(
        self,
        timestamp: datetime,
        indoor_temp: float,
        outdoor_temp: float,
        heating_offset: float,
        flow_temp: float,
        degree_minutes: float,
        indoor_measured: bool = True,
    ) -> None:
        """Record current thermal state.

        Args:
            timestamp: State timestamp
            indoor_temp: Current indoor temperature (°C)
            outdoor_temp: Current outdoor temperature (°C)
            heating_offset: Current heating curve offset (°C)
            flow_temp: Current flow temperature (°C)
            degree_minutes: Current thermal debt (DM/GM)
            indoor_measured: False when indoor_temp is a placeholder (no room sensor)
        """
        snapshot = ThermalSnapshot(
            timestamp=timestamp,
            indoor_temp=indoor_temp,
            outdoor_temp=outdoor_temp,
            heating_offset=heating_offset,
            flow_temp=flow_temp,
            degree_minutes=degree_minutes,
            indoor_measured=indoor_measured,
        )

        # A snapshot dated after now was never measured: a clock that ran ahead put it there. It must
        # not keep the present out; an older arrival behind real history is still ignored below.
        now = dt_util.utcnow().timestamp()
        while (
            self.state_history
            and timestamp.timestamp() < self.state_history[-1].timestamp.timestamp()
            and self.state_history[-1].timestamp.timestamp() > now
        ):
            self.state_history.pop()
        cycle = control_cycle(timestamp)
        if self.state_history:
            previous = self.state_history[-1].timestamp
            if timestamp.timestamp() < previous.timestamp():
                return
            if control_cycle(previous) == cycle:
                # One reading per control cycle: a second one in the same cycle replaces the first.
                self.state_history.pop()
        self.state_history.append(snapshot)
        # The lookback's cycles and the ones a day may miss, so such a day keeps both of its ends.
        oldest = cycle - self.lookback_hours * SAMPLES_PER_HOUR - PREDICTION_MAX_MISSED_CYCLES
        while self.state_history and control_cycle(self.state_history[0].timestamp) < oldest:
            self.state_history.popleft()

        _LOGGER.debug(
            "Recorded thermal state: indoor=%.1f°C, outdoor=%.1f°C, "
            "offset=%.1f°C, flow=%.1f°C, DM=%.0f",
            indoor_temp,
            outdoor_temp,
            heating_offset,
            flow_temp,
            degree_minutes,
        )

    def _measured_room(self) -> list[ThermalSnapshot]:
        """The snapshots whose room temperature was measured: the only ones a room figure may use.

        Without a room sensor the adapter shows DEFAULT_INDOOR_TEMP. Learned from as a reading, a
        constant 21 °C under a 22 °C target made the learned pre-heat vote +3.0 at weight 0.65 for a
        room nothing measured. The outdoor readings of the same snapshots are real, and stay.
        """
        if not self.state_history or not self.state_history[-1].indoor_measured:
            return []
        return self._recent_history(
            [snapshot for snapshot in self.state_history if snapshot.indoor_measured]
        )

    def _recent_history(self, snapshots: list[ThermalSnapshot]) -> list[ThermalSnapshot]:
        """Only the continuous suffix ending in a recent, non-future measurement.

        Counted in control cycles: PREDICTION_MAX_MISSED_CYCLES may be missing between two readings,
        and between the newest reading and the cycle running now.
        """
        if not snapshots:
            return []
        now = dt_util.utcnow()
        newest = snapshots[-1].timestamp
        step = PREDICTION_MAX_MISSED_CYCLES + 1
        if (
            newest.timestamp() > now.timestamp()
            or control_cycle(now) - control_cycle(newest) > step
        ):
            return []
        start = len(snapshots) - 1
        while start > 0:
            gap = control_cycle(snapshots[start].timestamp) - control_cycle(
                snapshots[start - 1].timestamp
            )
            if gap <= 0 or gap > step:
                break
            start -= 1
        return snapshots[start:]

    @staticmethod
    def forecast_temperatures(weather_data, hours: int) -> list[float]:
        """Sample actual future instants; missing hourly coverage cannot become a trusted input.

        Forecast timestamps are absolute instants, including both occurrences of a repeated local
        hour. Linear interpolation is allowed between adjacent hourly points, never across a gap
        or beyond coverage. A naive, duplicate or non-finite point makes the trajectory ambiguous.
        """
        points = []
        for hour in weather_data.forecast_hours:
            if hour.datetime.tzinfo is None or not isfinite(hour.temperature):
                return []
            points.append((hour.datetime.timestamp(), hour.temperature))
        points.sort()
        times = [instant for instant, _ in points]
        if not times or any(right <= left for left, right in zip(times, times[1:])):
            return []
        now = dt_util.utcnow()
        maximum_gap = (
            LEARNING_OBSERVATION_INTERVAL_MINUTES + PREDICTION_MAX_SAMPLE_GAP_MINUTES
        ) * 60
        temperatures = []
        for h in range(1, hours + 1):
            instant = (now + timedelta(hours=h)).timestamp()
            index = bisect_left(times, instant)
            if index < len(times) and times[index] == instant:
                temperatures.append(points[index][1])
                continue
            if index == 0 or index == len(times):
                return []
            before, after = points[index - 1], points[index]
            elapsed = after[0] - before[0]
            if elapsed > maximum_gap:
                return []
            fraction = (instant - before[0]) / elapsed
            temperatures.append(before[1] + fraction * (after[1] - before[1]))
        return temperatures

    def evaluate_layer(
        self,
        nibe_state,
        weather_data,
        target_temp: float,
        thermal_model,
        compressor_saturated: bool,
    ) -> PredictionLayerDecision:
        """Learned pre-heat: raise ahead of a room that a proven forecast puts under its target.

        The forecast is the thermal model's (AdaptiveThermalModel.forecast), for half the horizon
        of the owner's thermal mass: the room that many hours ahead with the offset held at 0,
        from the room now and the weather forecast. It may raise only once it has beaten "no
        change" on later hours by LEARNING_CONFIDENCE_THRESHOLD, only by the shortfall its own
        largest miss there does not explain, and by no more than the highest offset it has seen
        held. A compressor that is already flat out is not asked: a raise adds no heat there.

        Args:
            nibe_state: Current NIBE state
            weather_data: Weather forecast data
            target_temp: Target indoor temperature
            thermal_model: The engine's thermal model
            compressor_saturated: No frequency left to give - CompressorSaturation's verdict, or
                the pump at the maximum frequency it publishes

        Returns:
            The raise at LAYER_WEIGHT_PREDICTION, or weight 0 with the reason it stays silent
        """

        def silent(reason: str) -> PredictionLayerDecision:
            return PredictionLayerDecision("Learned Pre-heat", 0.0, 0.0, reason)

        if not getattr(nibe_state, "indoor_temp_valid", True):
            return silent("No room sensor")
        if compressor_saturated:
            return silent("Pump at full speed")
        hours = int(thermal_model.get_prediction_horizon()) // 2
        fit = getattr(thermal_model, "forecast", None)
        forecast = fit(hours) if fit else None
        if forecast is None or forecast.skill < LEARNING_CONFIDENCE_THRESHOLD:
            return silent("No proven room forecast")
        weather = self.forecast_temperatures(weather_data, hours) if weather_data else []
        if not weather:
            return silent("No weather forecast")
        room = forecast.room_after(nibe_state.indoor_temp, sum(weather) / hours, 0.0)
        if room is None:
            return silent("Outside what the forecast has seen")
        if nibe_state.outdoor_temp < PREDICTION_OUTDOOR_EXTREME_COLD:
            threshold, most = (
                PREDICTION_COMFORT_THRESHOLD_EXTREME_COLD,
                PREDICTION_PREHEAT_MAX_EXTREME_COLD,
            )
        elif nibe_state.outdoor_temp < PREDICTION_OUTDOOR_COLD:
            threshold, most = PREDICTION_COMFORT_THRESHOLD_COLD, PREDICTION_PREHEAT_MAX_COLD
        else:
            threshold, most = PREDICTION_COMFORT_THRESHOLD_MILD, PREDICTION_PREHEAT_MAX_MILD
        short = target_temp - room - forecast.max_error
        offset = min(short / forecast.coefficients[3], most, forecast.offset_range[1])
        if short <= threshold or offset <= 0.0:
            return silent("No pre-heat needed")
        return PredictionLayerDecision(
            "Learned Pre-heat",
            offset,
            LAYER_WEIGHT_PREDICTION,
            f"room forecast {target_temp - room:.1f}°C under target in {hours} h",
        )

    def _calculate_prediction_confidence(
        self, snapshots: list[ThermalSnapshot] | None = None
    ) -> float:
        """Calculate confidence in predictions based on history quality.

        Args:
            snapshots: The history to judge; the measured room by default. The outdoor trend passes
                every snapshot, as it always did.

        Returns:
            Confidence 0-1
        """
        room = self._measured_room() if snapshots is None else self._recent_history(snapshots)
        if len(room) < 4:
            return 0.0

        # Base confidence on history length
        history_confidence = min(
            seconds_between(room[0].timestamp, room[-1].timestamp) / (24 * 3600), 1.0
        )

        # Data consistency (low variance in last hour = higher confidence)
        recent_temps = [s.indoor_temp for s in room[-SAMPLES_PER_HOUR:]]
        if len(recent_temps) > 4:
            temp_variance = np.std(recent_temps)
            # Low variance in reasonable range = good
            consistency = 1.0 - min(temp_variance / 2.0, 1.0)
        else:
            consistency = 0.5

        # Weighted combination
        return history_confidence * 0.6 + consistency * 0.4

    def get_current_trend(self) -> ThermalTrendDict:
        """Get current temperature trend analysis.

        Returns:
            Dictionary with trend information
        """
        room = self._measured_room()
        if len(room) < 8:
            return {
                "trend": "unknown",
                "rate_per_hour": 0.0,
                "confidence": 0.0,
                "samples": 0,
            }

        # Calculate temperature change over last 2 hours
        current = room[-1]
        two_hours_ago = (
            room[-(SAMPLES_PER_HOUR * 2)] if len(room) >= SAMPLES_PER_HOUR * 2 else room[0]
        )

        time_delta = seconds_between(two_hours_ago.timestamp, current.timestamp) / 3600
        temp_delta = current.indoor_temp - two_hours_ago.indoor_temp

        if time_delta > 0:
            rate = temp_delta / time_delta
        else:
            rate = 0.0

        if rate > 0.1:
            trend = "rising"
        elif rate < -0.1:
            trend = "falling"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "rate_per_hour": rate,
            "confidence": self._calculate_prediction_confidence(room),
            "samples": len(room),
        }

    def get_outdoor_trend(self) -> OutdoorTrendDict:
        """Get outdoor temperature trend from BT1 sensor history.

        Real-time outdoor trend can detect weather changes BEFORE forecast updates.
        Useful for proactive pre-heating when outdoor temp dropping rapidly.

        Returns:
            Dictionary with outdoor trend information
        """
        history = self._recent_history(list(self.state_history))
        if len(history) < 8:
            return {
                "trend": "unknown",
                "rate_per_hour": 0.0,
                "confidence": 0.0,
                "samples": 0,
                "temp_change_last_2h": 0.0,
            }

        # Calculate outdoor temperature change over last 2 hours
        current = history[-1]
        two_hours_ago = (
            history[-(SAMPLES_PER_HOUR * 2)] if len(history) >= SAMPLES_PER_HOUR * 2 else history[0]
        )

        time_delta = seconds_between(two_hours_ago.timestamp, current.timestamp) / 3600
        outdoor_delta = current.outdoor_temp - two_hours_ago.outdoor_temp

        if time_delta > 0:
            rate = outdoor_delta / time_delta
        else:
            rate = 0.0

        # Classify trend (outdoor changes faster than indoor)
        if rate > 0.5:
            trend = "warming_rapidly"
        elif rate > 0.2:
            trend = "warming"
        elif rate < -0.5:
            trend = "cooling_rapidly"
        elif rate < -0.2:
            trend = "cooling"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "rate_per_hour": rate,
            "confidence": self._calculate_prediction_confidence(list(history)),
            "samples": len(history),
            "temp_change_last_2h": outdoor_delta,
        }

    def to_dict(self) -> PredictorStateDict:
        """Serialize predictor to dictionary for persistence.

        Returns:
            Dictionary representation suitable for JSON serialization
        """
        return {
            "lookback_hours": self.lookback_hours,
            "state_history": [
                {
                    "timestamp": snapshot.timestamp.isoformat(),
                    "indoor_temp": snapshot.indoor_temp,
                    "outdoor_temp": snapshot.outdoor_temp,
                    "heating_offset": snapshot.heating_offset,
                    "flow_temp": snapshot.flow_temp,
                    "degree_minutes": snapshot.degree_minutes,
                    "indoor_measured": snapshot.indoor_measured,
                }
                for snapshot in self.state_history
            ],
        }

    @classmethod
    def from_dict(cls, data: PredictorStateDict) -> "ThermalStatePredictor":
        """Deserialize predictor from dictionary.

        Args:
            data: Dictionary from to_dict()

        Returns:
            Restored ThermalStatePredictor instance
        """
        predictor = cls(lookback_hours=data.get("lookback_hours", 24))

        # Restore state history. A snapshot dated after now was never measured, and kept it would
        # prune the real day behind it.
        now = dt_util.utcnow().timestamp()
        for snapshot_data in sorted(
            data.get("state_history", []),
            key=lambda row: datetime.fromisoformat(row["timestamp"]).timestamp(),
        ):
            snapshot = ThermalSnapshot(
                timestamp=datetime.fromisoformat(snapshot_data["timestamp"]),
                indoor_temp=snapshot_data["indoor_temp"],
                outdoor_temp=snapshot_data["outdoor_temp"],
                heating_offset=snapshot_data["heating_offset"],
                flow_temp=snapshot_data["flow_temp"],
                degree_minutes=snapshot_data["degree_minutes"],
                # Stored before the flag existed: read as measured, as it was. A placeholder among
                # them leaves the 24-hour history within a day.
                indoor_measured=snapshot_data.get("indoor_measured", True),
            )
            if snapshot.timestamp.timestamp() > now:
                continue
            predictor.record_state(
                snapshot.timestamp,
                snapshot.indoor_temp,
                snapshot.outdoor_temp,
                snapshot.heating_offset,
                snapshot.flow_temp,
                snapshot.degree_minutes,
                indoor_measured=snapshot.indoor_measured,
            )

        return predictor
