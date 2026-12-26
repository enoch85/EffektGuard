"""The house's hourly history, and the room forecast fitted on it.

Each hour the coordinator records the room, the outdoor temperature and the offset the pump held
since the hour before. `thermal_forecast.fit_forecast` fits a forecast on the earlier half of that
history and scores it on the later half; the learned pre-heat may raise only on a forecast that
has proven itself there.
"""

import logging
from collections import deque
from datetime import datetime, timedelta
from math import isfinite
from typing import TypedDict

from homeassistant.util import dt as dt_util

from ..const import (
    LEARNING_OBSERVATION_INTERVAL_MINUTES,
    LEARNING_OBSERVATION_WINDOW,
    PREDICTION_MAX_MISSED_CYCLES,
    PREDICTION_MAX_SAMPLE_GAP_MINUTES,
)
from ..utils.time_utils import control_cycle
from .learning_types import AdaptiveThermalObservation, RoomForecast
from .thermal_forecast import fit_forecast
from .thermal_layer import prediction_horizon_for

_LOGGER = logging.getLogger(__name__)


class ObservationDict(TypedDict):
    """Dictionary representation of a thermal observation."""

    timestamp: str
    indoor_temp: float
    outdoor_temp: float
    heating_offset: float
    time_delta_hours: float
    applied_offset_mean: float | None


class AdaptiveModelStateDict(TypedDict):
    """Serialized adaptive model state for persistence."""

    thermal_mass: float
    learned_parameters: dict[str, float] | None
    observations: list[ObservationDict]


class AdaptiveThermalModel:
    """The engine's thermal model in an installation: the owner's setting and the hourly history.

    `thermal_mass` is the owner's setting and nothing here changes it: the price layer's look-ahead
    and the pre-heat horizons read it every cycle.
    """

    def __init__(self, initial_thermal_mass: float = 1.0):
        """Initialize adaptive thermal model.

        Args:
            initial_thermal_mass: The owner's thermal mass setting (1.0 = normal)
        """
        self.thermal_mass = initial_thermal_mass
        self.observations: deque[AdaptiveThermalObservation] = deque(
            maxlen=LEARNING_OBSERVATION_WINDOW
        )
        # What older versions stored: kept in the store, and no decision uses it
        self.learned_parameters: dict[str, float] = {}
        self._forecasts: dict[int, RoomForecast | None] = {}
        # The register between observations (track_applied_offset): what the pump holds and since
        # which read, the degree-seconds followed since the last observation, and whether every
        # read since then confirmed what was held. Not stored: after a restart the first interval
        # is unfollowed.
        self._held_offset: float | None = None
        self._held_since: datetime | None = None
        self._followed_degree_seconds = 0.0
        self._followed_unbroken = False

    def track_applied_offset(
        self, read_at: datetime, read_offset: float, held_offset: float
    ) -> None:
        """Follow the register between observations, one call per control cycle.

        `read_offset` is what the pump reported at `read_at`; `held_offset` is what it should hold
        from then on - the same value, or the write just sent. The stretch since the previous read
        counts as spent at the previous value only when this read confirms that value and at most
        PREDICTION_MAX_MISSED_CYCLES control cycles went unread in between. A first read, a longer
        gap, a write that did not land, a register something else moved, or a reading that is not
        a number leaves the interval that the next observation ends unfollowed: a proposal that
        was never confirmed is not what the pump held.
        """
        cycles = (
            control_cycle(read_at) - control_cycle(self._held_since)
            if self._held_since is not None
            else 0
        )
        if read_offset == self._held_offset and 0 < cycles <= PREDICTION_MAX_MISSED_CYCLES + 1:
            self._followed_degree_seconds += read_offset * (
                read_at.timestamp() - self._held_since.timestamp()
            )
        else:
            self._followed_unbroken = False
        self._held_offset = held_offset
        self._held_since = read_at

    def record_observation(
        self,
        timestamp: datetime,
        indoor_temp: float,
        outdoor_temp: float,
        heating_offset: float,
    ) -> None:
        """Record one hourly observation.

        Args:
            timestamp: When the pump was read
            indoor_temp: Current indoor temperature (°C)
            outdoor_temp: Current outdoor temperature (°C)
            heating_offset: The offset register at the observation (°C): one reading, kept for
                the record. What the pump held since the last observation is applied_offset_mean.
        """
        if not all(isfinite(value) for value in (indoor_temp, outdoor_temp, heating_offset)):
            return
        # An observation dated after now was never measured: a clock that ran ahead put it there.
        # It must not keep the present out; an older arrival behind real history is ignored.
        now = dt_util.utcnow().timestamp()
        while (
            self.observations
            and timestamp.timestamp() < self.observations[-1].timestamp.timestamp()
            and self.observations[-1].timestamp.timestamp() > now
        ):
            self.observations.pop()
            self._forecasts = {}
        if (
            self.observations
            and timestamp.timestamp() <= self.observations[-1].timestamp.timestamp()
        ):
            return
        time_delta_hours = 0.0
        applied_offset_mean = None
        if self.observations:
            seconds = timestamp.timestamp() - self.observations[-1].timestamp.timestamp()
            time_delta_hours = timedelta(seconds=seconds) / timedelta(hours=1)
            # Only when the register was followed without a break from that observation to this
            # very read.
            if self._followed_unbroken and self._held_since == timestamp:
                applied_offset_mean = self._followed_degree_seconds / seconds
        self.observations.append(
            AdaptiveThermalObservation(
                timestamp=timestamp,
                indoor_temp=indoor_temp,
                outdoor_temp=outdoor_temp,
                heating_offset=heating_offset,
                time_delta_hours=time_delta_hours,
                applied_offset_mean=applied_offset_mean,
            )
        )
        # The next interval is followed from here, if the register is known from this very read.
        self._followed_degree_seconds = 0.0
        self._followed_unbroken = self._held_since == timestamp
        self._forecasts = {}

    def forecast(self, hours: int) -> RoomForecast | None:
        """The room forecast `hours` ahead, fitted once per hour; None unless the history ends now.

        A history that an observation made now would no longer continue is of a house as it was:
        after an outage the first decision comes before the first new observation. One dated after
        now was written by a clock that ran ahead, and stands until the next observation drops it.
        """
        if not self.observations:
            return None
        reach = timedelta(
            minutes=LEARNING_OBSERVATION_INTERVAL_MINUTES + PREDICTION_MAX_SAMPLE_GAP_MINUTES
        ).total_seconds()
        age = dt_util.utcnow().timestamp() - self.observations[-1].timestamp.timestamp()
        if not 0.0 <= age <= reach:
            return None
        if hours not in self._forecasts:
            self._forecasts[hours] = fit_forecast(list(self.observations), hours)
        return self._forecasts[hours]

    def get_prediction_horizon(self) -> float:
        """How far ahead a house of the owner's thermal mass must look. See prediction_horizon_for."""
        return prediction_horizon_for(self.thermal_mass)

    def to_dict(self) -> AdaptiveModelStateDict:
        """Serialize model state to dictionary for storage.

        Returns:
            Dictionary with all model state
        """
        return {
            "thermal_mass": self.thermal_mass,
            "learned_parameters": dict(self.learned_parameters or {}),
            "observations": [
                {
                    "timestamp": obs.timestamp.isoformat(),
                    "indoor_temp": obs.indoor_temp,
                    "outdoor_temp": obs.outdoor_temp,
                    "heating_offset": obs.heating_offset,
                    "time_delta_hours": obs.time_delta_hours,
                    "applied_offset_mean": obs.applied_offset_mean,
                }
                for obs in self.observations
            ],
        }

    @classmethod
    def from_dict(cls, data: AdaptiveModelStateDict) -> "AdaptiveThermalModel":
        """Restore model state from dictionary.

        Args:
            data: Serialized model state

        Returns:
            Restored AdaptiveThermalModel instance
        """
        model = cls(initial_thermal_mass=data.get("thermal_mass", 1.0))

        if data.get("learned_parameters"):
            model.learned_parameters = data["learned_parameters"]

        # Restore the same bounded observation window used for learning.
        for obs_data in data.get("observations") or []:
            try:
                obs = AdaptiveThermalObservation(
                    timestamp=datetime.fromisoformat(obs_data["timestamp"]),
                    indoor_temp=obs_data["indoor_temp"],
                    outdoor_temp=obs_data["outdoor_temp"],
                    heating_offset=obs_data["heating_offset"],
                    time_delta_hours=obs_data.get("time_delta_hours", 0.0),
                    # Absent in a store written before the field existed: such an observation
                    # keeps its single reading and cannot stand in for what the pump held.
                    applied_offset_mean=obs_data.get("applied_offset_mean"),
                )
                model.observations.append(obs)
            except (KeyError, ValueError, TypeError) as e:
                _LOGGER.warning("Failed to restore observation: %s", e)
                continue

        return model
