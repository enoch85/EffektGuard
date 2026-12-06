"""The room forecast: fitted on the earlier half of the hourly history, scored on the later half.

Least squares with a rank check: https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
"""

from collections.abc import Sequence
from datetime import timedelta

import numpy as np

from ..const import (
    LEARNING_MIN_OBSERVATIONS,
    LEARNING_OBSERVATION_INTERVAL_MINUTES,
    PREDICTION_MAX_SAMPLE_GAP_MINUTES,
    THERMAL_FORECAST_MIN_VALIDATION_ORIGINS,
    THERMAL_FORECAST_RANK_TOLERANCE,
    THERMAL_FORECAST_SENSOR_QUANTUM,
    THERMAL_FORECAST_TRAIN_FRACTION,
)
from .learning_types import AdaptiveThermalObservation, RoomForecast


def fit_forecast(
    observations: Sequence[AdaptiveThermalObservation], hours: int
) -> RoomForecast | None:
    """Fit the room `hours` ahead; its skill is the squared error it removes from "no change".

    Only the unbroken hourly run that ends at the newest observation is used, and only origins
    whose target lies that many real hours later and whose every hour in between carries the
    offset the pump held through it. A fit that is ill-conditioned, flat, or that has the room
    running away or more offset cooling the house returns None.
    """
    interval = timedelta(minutes=LEARNING_OBSERVATION_INTERVAL_MINUTES).total_seconds()
    jitter = timedelta(minutes=PREDICTION_MAX_SAMPLE_GAP_MINUTES).total_seconds()
    run = list(observations[-1:])
    for earlier in reversed(observations[:-1]):
        elapsed = run[-1].timestamp.timestamp() - earlier.timestamp.timestamp()
        if elapsed > interval + jitter:
            break
        if elapsed >= interval - jitter:
            run.append(earlier)
    run.reverse()
    count = len(run) - hours
    split = int(len(run) * THERMAL_FORECAST_TRAIN_FRACTION)
    if (
        hours <= 0
        or len(run) < LEARNING_MIN_OBSERVATIONS
        or split <= hours
        or count - split < THERMAL_FORECAST_MIN_VALIDATION_ORIGINS
    ):
        return None
    times = np.asarray([o.timestamp.timestamp() for o in run])
    room = np.asarray([o.indoor_temp for o in run], dtype=float)
    outdoor = np.asarray([o.outdoor_temp for o in run], dtype=float)
    if not (np.isfinite(room).all() and np.isfinite(outdoor).all()):
        return None
    # What the pump held over each hour is carried by the observation that ends it. A mean counts
    # only when it was measured from the run's previous observation: one measured from a reading
    # this run skipped covers part of the hour. heating_offset, one reading, is never used.
    held = np.asarray(
        [np.nan if o.applied_offset_mean is None else o.applied_offset_mean for o in run],
        dtype=float,
    )
    since = np.asarray([timedelta(hours=o.time_delta_hours).total_seconds() for o in run])
    followed = np.isfinite(held) & np.isclose(since, np.diff(times, prepend=times[0]))

    def ahead(values: np.ndarray) -> np.ndarray:
        """The sum of each origin's next `hours` values."""
        sums = np.concatenate(([0.0], np.cumsum(values)))
        return sums[hours + 1 :] - sums[1 : count + 1]

    # Each origin: the room now, the mean weather of the hours ahead, and the offset held over
    # them - each hour's mean for as long as that hour really was.
    span = times[hours:] - times[:count]
    features = np.column_stack(
        (
            np.ones(count),
            room[:count],
            ahead(outdoor) / hours,
            ahead(np.where(followed, held * since, 0.0)) / span,
        )
    )
    targets = room[hours:] - room[:count]
    # An origin counts only where its target lies `hours` real hours later and every hour in
    # between was followed.
    usable = (np.abs(span - hours * interval) <= jitter) & (ahead(~followed) == 0)
    # Training origins end before their targets can reach the later half.
    training = np.flatnonzero(usable[: split - hours])
    validation = split + np.flatnonzero(usable[split:])
    if len(validation) < THERMAL_FORECAST_MIN_VALIDATION_ORIGINS or len(training) < len(
        features[0]
    ):
        return None
    center = features[training, 1:].mean(axis=0)
    scale = features[training, 1:].std(axis=0)
    if (scale <= THERMAL_FORECAST_RANK_TOLERANCE).any():
        return None
    normalized = features.copy()
    normalized[:, 1:] = (normalized[:, 1:] - center) / scale
    try:
        fitted, _, rank, _ = np.linalg.lstsq(
            normalized[training], targets[training], rcond=THERMAL_FORECAST_RANK_TOLERANCE
        )
    except np.linalg.LinAlgError:
        return None
    coefficients = fitted.copy()
    coefficients[1:] /= scale
    coefficients[0] -= float(np.dot(coefficients[1:], center))
    # The room must settle, not run away, and more offset must not predict a colder room.
    if rank != len(fitted) or not -1.0 <= coefficients[1] <= 0.0 or coefficients[3] <= 0.0:
        return None
    errors = normalized[validation] @ fitted - targets[validation]
    no_change = float(np.mean(targets[validation] ** 2))
    # A room that moved less than the sensor can show gives "no change" nothing to be beaten at.
    skill = (
        max(0.0, 1.0 - float(np.mean(errors**2)) / no_change)
        if no_change > THERMAL_FORECAST_SENSOR_QUANTUM**2
        else 0.0
    )
    # What the fit saw, over the training origins only.
    ranges = [
        (float(features[training, i].min()), float(features[training, i].max()))
        for i in range(1, 4)
    ]
    return RoomForecast(
        hours=hours,
        coefficients=tuple(float(c) for c in coefficients),
        skill=skill,
        max_error=float(np.max(np.abs(errors))),
        room_range=ranges[0],
        outdoor_range=ranges[1],
        offset_range=ranges[2],
    )
