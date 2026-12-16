"""DHW (Domestic Hot Water) optimizer for EffektGuard.

Intelligent DHW scheduling that coordinates with space heating to maximize
efficiency while preventing thermal debt accumulation.

Based on POST_PHASE_5_ROADMAP.md Phase 8 research and Forum_Summary.md findings.

Priority order:
1. Space heating comfort (indoor temp > target - 0.5°C)
2. DHW safety minimum (≥30°C for price optimization, ≥20°C critical)
3. Thermal debt prevention (climate-aware DM thresholds)
4. Space heating target (±0.3°C)
5. DHW comfort (50°C normal)
6. NIBE's automatic Legionella prevention (MONITOR ONLY - we don't trigger it)

DHW Heating Speed (enoch85):
- Tank heat-up: 1-2 hours (MUCH faster than UFH space heating!)
- No thermal mass delays like concrete slab UFH (6+ hours)
"""

import logging
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TypedDict

from ..const import (
    DEFAULT_DHW_TARGET_TEMP,
    DHW_AMOUNT_HEATING_BUFFER,
    DHW_COOLING_RATE,
    DHW_DEFAULT_HEATING_RATE,
    DHW_EXTENDED_RUNTIME_MINUTES,
    DHW_HEATING_RATE_MAX,
    DHW_HEATING_RATE_MIN,
    DHW_LEGIONELLA_DETECT,
    DHW_LEGIONELLA_MAX_DAYS,
    DHW_LEGIONELLA_OVERDUE_DAYS,
    DHW_LEGIONELLA_PREVENT_TEMP,
    DHW_MAX_TEMP,
    DHW_MAX_TEMP_VALIDATION,
    DHW_MIN_RUN_MINUTES,
    DHW_NORMAL_RUNTIME_MINUTES,
    DHW_OPTIMAL_WINDOW_MIN_SAVINGS,
    DHW_OPTIMAL_WINDOW_MIN_TIME_BUFFER,
    DHW_PREHEAT_TARGET_OFFSET,
    DHW_SCHEDULED_WINDOW_HOURS,
    DHW_SAFETY_CRITICAL,
    DHW_SAFETY_MIN,
    DHW_SAFETY_RUNTIME_MINUTES,
    DHW_SCHEDULING_WINDOW_MAX,
    DHW_SPACE_HEATING_DEFICIT_THRESHOLD,
    DHW_SPACE_HEATING_OUTDOOR_THRESHOLD,
    DHW_TREND_DEFICIT_THRESHOLD,
    DHW_TREND_RATE_THRESHOLD,
    DM_CRITICAL_T2_MARGIN,
    DM_THRESHOLD_IMMERSION_LIMIT,
    MIN_TEMP_LIMIT,
    DM_DHW_ABORT_BUFFER,
    DM_DHW_ABORT_FALLBACK,
    DM_DHW_BLOCK_FALLBACK,
    DM_RECOVERY_SAFETY_BUFFER,
    DM_THRESHOLD_START,
    MIN_DHW_TARGET_TEMP,
    MINUTES_PER_QUARTER,
    QuarterClassification,
    SPACE_HEATING_DEMAND_DROP_HOURS,
    SPACE_HEATING_DEMAND_HIGH_THRESHOLD,
    SPACE_HEATING_DEMAND_LOW_THRESHOLD,
    SPACE_HEATING_DEMAND_MODERATE_THRESHOLD,
)
from homeassistant.util import dt as dt_util

from ..adapters.gespot_adapter import index_containing
from ..utils.episode import Episode
from ..utils.price_math import price_savings_fraction
from ..utils.time_utils import after, seconds_between
from .thermal_layer import estimate_dm_recovery_time, get_thermal_debt_status
from .price_layer import PriceAnalyzer
from ..utils.volatile_helpers import get_volatile_info

_LOGGER = logging.getLogger(__name__)

# The scheduler's datetimes that survive a restart, saved and restored alike.
_PERSISTED_TIMESTAMPS = ("last_legionella_boost", "last_hygiene_fallback")
_CHEAP_CLASSES = (QuarterClassification.CHEAP, QuarterClassification.VERY_CHEAP)


class DemandPeriodInfoDict(TypedDict):
    """Information about an upcoming demand period (KISS version)."""

    min_amount_minutes: float  # Minimum hot water minutes required
    target_temp: float  # Fallback target temp if amount sensor unavailable
    availability_time: datetime  # When water should be ready
    hours_until: float  # Hours until availability time
    within_scheduled_window: (
        bool  # True if within DHW_SCHEDULED_WINDOW_HOURS of target (active scheduling)
    )


class DHWScheduleWindowDict(TypedDict):
    """Recommended DHW heating window."""

    start_time: datetime
    end_time: datetime
    reason: str


@dataclass
class DHWScheduleDecision:
    """DHW scheduling decision with safety conditions.

    IMPORTANT: max_runtime_minutes is for MONITORING/LOGGING only, not auto-off control.
    NIBE controls actual DHW completion based on BT7 reaching target temperature.
    We monitor abort_conditions (thermal debt, indoor temp) to decide if we should
    request NIBE to stop heating early via temp lux switch.

    Workflow:
    1. Decision says should_heat=True → Turn on temp lux switch
    2. NIBE heats DHW until BT7 reaches target OR coordinator detects abort condition
    3. If abort condition hit → Turn off temp lux switch early
    4. max_runtime_minutes is reference for logging/diagnostics, not enforced timer
    5. No new boost starts until DHW_CONTROL_MIN_INTERVAL_MINUTES after this one started

    The coordinator keeps DHW_CONTROL_MIN_INTERVAL_MINUTES (60 min) between starts
    to avoid switch spam and allow NIBE to complete heating cycles.
    """

    should_heat: bool
    priority_reason: str
    target_temp: float
    max_runtime_minutes: int  # Reference for logging - not enforced auto-off timer
    abort_conditions: list[str]  # Monitor these to decide early abort
    recommended_start_time: datetime | None = None
    # Safety's decision. A refusal for the house - thermal debt, a cold or fast-cooling room, the
    # safety gate - ends a running boost at once; any other waits out its DHW_MIN_RUN_MINUTES. So does
    # every refusal of the scheduled window but the safety gate's: the window outranks thermal debt
    # and the room to start a boost, and they do not cut its minimum run short either. A heat for a
    # tank below DHW_SAFETY_MIN starts even if it would finish sooner than the minimum run.
    for_safety: bool = False
    # The scheduled window's own heat (RULE 0, LANE 1): the tank is short of the set hour's target.
    # It starts even if the tank would reach the target sooner than the minimum run, and then runs
    # the minimum run: the set hour needs its minutes or its temperature (the owner, 2026-11-23).
    for_schedule: bool = False

    def __post_init__(self):
        """Validate decision consistency.

        Ensures user always knows when DHW will be available.
        Prevents regression to "Unknown" sensor state.
        """
        # If not heating, MUST provide next opportunity
        if not self.should_heat and self.recommended_start_time is None:
            raise ValueError(
                f"DHW decision '{self.priority_reason}' blocks heating "
                f"but doesn't provide recommended_start_time. "
                f"User needs to know when DHW will resume!"
            )

        # If heating now, recommended_start_time should be current time or None
        # (None is acceptable for immediate heating as sensor shows "pending")


@dataclass
class DHWRecommendation:
    """Complete DHW recommendation result.

    Contains all information needed for display and control:
    - Human-readable recommendation and summary
    - Machine-readable planning details
    - Raw decision for control logic

    Moved from coordinator._calculate_dhw_recommendation for shared reuse.
    """

    recommendation: str  # Human-readable recommendation text
    summary: str  # Multi-line planning summary for display
    details: dict  # Machine-readable planning details
    decision: DHWScheduleDecision | None  # Raw decision for control logic


@dataclass
class DHWDemandPeriod:
    """User-defined high DHW demand period.

    IMPORTANT: availability_hour is when hot water should be READY (available),
    not when heating should start. The optimizer calculates backwards to determine
    when to start heating based on current DHW amount and min_amount_minutes.

    Example: If availability_hour=20 and min_amount_minutes=5, the system ensures
    at least 5 minutes of hot water is available by 20:00.
    """

    availability_hour: int  # 0-23 - Hour when water should be READY (not heating start)
    target_temp: float  # Target DHW temp by this time
    duration_hours: int  # How long high demand lasts
    min_amount_minutes: int = 5  # Minimum minutes of hot water required at availability time

    def __post_init__(self):
        """Validate types and ranges after initialization.

        Catches configuration errors early before they cause runtime failures.
        """
        # Type validation
        if not isinstance(self.availability_hour, int):
            raise TypeError(
                f"availability_hour must be int, got {type(self.availability_hour).__name__}. "
                f"Check config flow conversion."
            )

        if not isinstance(self.duration_hours, int):
            raise TypeError(f"duration_hours must be int, got {type(self.duration_hours).__name__}")

        if not isinstance(self.min_amount_minutes, int):
            raise TypeError(
                f"min_amount_minutes must be int, got {type(self.min_amount_minutes).__name__}"
            )

        # Range validation
        if not 0 <= self.availability_hour <= 23:
            raise ValueError(f"availability_hour must be 0-23, got {self.availability_hour}")

        if not 0 < self.duration_hours <= 24:
            raise ValueError(f"duration_hours must be 1-24, got {self.duration_hours}")

        if not 1 <= self.min_amount_minutes <= 30:
            raise ValueError(f"min_amount_minutes must be 1-30, got {self.min_amount_minutes}")

        if self.target_temp < DHW_SAFETY_MIN or self.target_temp > DHW_MAX_TEMP_VALIDATION:
            raise ValueError(
                f"target_temp must be {DHW_SAFETY_MIN}-{DHW_MAX_TEMP_VALIDATION}°C (safety range), "
                f"got {self.target_temp}"
            )


class IntelligentDHWScheduler:
    """Intelligent DHW scheduling with thermal debt prevention.

    IMPORTANT: This class MONITORS NIBE's automatic Legionella protection (the pump's own
    periodic increase, see DHW_LEGIONELLA_DETECT in const.py); it cannot perform one itself,
    because temporary lux stops below the 55 C that function heats to.

    CLIMATE-AWARE THRESHOLDS:
    DHW blocking thresholds are now dynamic based on climate zone and outdoor temperature.
    Uses ClimateZoneDetector to determine appropriate DM thresholds for current conditions.
    Fallback constants from const.py used only if climate detector unavailable.

    SHARED LAYER REUSE (Phase 10):
    When emergency_layer is provided, uses EmergencyLayer.should_block_dhw() for
    consistent thermal debt blocking logic with space heating optimization.
    """

    def __init__(
        self,
        demand_periods: list[DHWDemandPeriod] | None = None,
        climate_detector=None,  # Climate zone detector for dynamic thresholds
        user_target_temp: float | None = None,  # User-configured DHW target temperature
        emergency_layer=None,  # Optional EmergencyLayer for shared DM blocking logic
        price_analyzer: PriceAnalyzer | None = None,  # Optional for shared price logic
        min_temp_limit: float = MIN_TEMP_LIMIT,  # The safety floor, as the engine holds it
    ):
        """Initialize DHW scheduler.

        Args:
            demand_periods: User-defined high demand periods (e.g., morning showers)
            climate_detector: Optional ClimateZoneDetector for dynamic DM thresholds
            user_target_temp: User-configured DHW target temperature (°C)
            emergency_layer: Optional EmergencyLayer for shared thermal debt blocking logic.
                If provided, uses emergency_layer.should_block_dhw() for consistent
                behavior with space heating optimization.
            price_analyzer: Optional PriceAnalyzer for shared price forecast logic.
                If provided, uses price_analyzer.find_cheapest_window() for consistent
                window search with space heating optimization.
            min_temp_limit: The safety floor (utils/safety_floor.py). The coordinator keeps it equal
                to the engine's.
        """
        self.demand_periods = demand_periods or []
        self.min_temp_limit = min_temp_limit
        self.climate_detector = climate_detector
        self.emergency_layer = emergency_layer
        self.price_analyzer = price_analyzer
        self.last_legionella_boost: datetime | None = None
        # A scheduled window that SAFETY refused. The owner asked for hot water and safety said not
        # yet - which is a debt to be settled the moment the house is out of danger, not a shower
        # silently cancelled. Cleared when the tank is where the window itself stops forcing heat.
        self._scheduled_window_owed: bool = False
        # RULE 1's hold for thermal debt, a scheduled window refused for safety and one deferred for
        # a PEAK price are each reported when they begin and when they end, not on every cycle.
        self._thermal_debt_hold = Episode()
        self._safety_refusal = Episode()
        self._peak_deferral = Episode()
        # The control cycle these reports count by (calculate_recommendation's cycle).
        self._cycle = 0
        # Whether the missing high-temperature cycle has been reported: once per stretch without one,
        # which ends when a cycle is seen (logged there), not on every cycle it lasts.
        self._reported_hygiene_overdue: bool = False
        # The hygiene fallback (RULE 2.3): when its last run ran its course (persisted), whether this
        # cycle decided to run it, and whether the charge in progress was started by it.
        self.last_hygiene_fallback: datetime | None = None
        self._hygiene_run: bool = False
        self._hygiene_charge: bool = False
        self.bt7_history: deque = deque(maxlen=48)  # 4 hours at the 5-minute cycle

        # Learned DHW heating rate (persisted across restarts)
        # Uses weighted average of observations for accuracy
        self.learned_heating_rate: float | None = None
        self.heating_rate_observations: int = 0  # Count for weighted average
        # The pump's hot-water charge in progress, as its priority reports it: (POSIX time, BT7) at
        # its first reading. A charge is one observation, learned when the priority leaves hot
        # water, so a reading that pauses mid-charge cannot split it, nor a restart repeat it.
        self._charge_start: tuple[float, float] | None = None

        # Set user target temperature
        # Priority: 1) Explicit parameter, 2) First demand period, 3) DEFAULT_DHW_TARGET_TEMP
        if user_target_temp is not None:
            self.user_target_temp = user_target_temp
        elif self.demand_periods:
            self.user_target_temp = self.demand_periods[0].target_temp
        else:
            self.user_target_temp = DEFAULT_DHW_TARGET_TEMP

        if self.emergency_layer:
            _LOGGER.info(
                "DHW optimizer initialized with shared EmergencyLayer for thermal debt blocking"
            )
        elif self.climate_detector:
            _LOGGER.info(
                "DHW optimizer initialized with climate-aware thresholds: %s zone",
                self.climate_detector.zone_info.name,
            )
        else:
            _LOGGER.warning(
                "DHW optimizer initialized without climate detector, using fallback thresholds "
                "(DM block: %.0f, abort: %.0f)",
                DM_DHW_BLOCK_FALLBACK,
                DM_DHW_ABORT_FALLBACK,
            )

        if self.price_analyzer:
            _LOGGER.info("DHW optimizer initialized with shared PriceAnalyzer for window search")

    def update_bt7_temperature(
        self, temp: float, timestamp: datetime, charging: bool | None = None
    ) -> None:
        """Update the BT7 history, and see NIBE's high-temperature cycle when the tank reaches it.

        A cycle is seen the moment BT7 reaches DHW_LEGIONELLA_DETECT - the rule the recorder
        restore uses too. It used to be seen only once the tank had also cooled 3 C below its peak
        inside this 4-hour history, and the owner's F750 takes 5.5-17.7 h to do that: none of its
        cycles in October 2026 was seen, so the hygiene boost ran on every stable cheap period.

        Args:
            temp: Current DHW temperature (BT7 top preferred, BT6 charging acceptable)
            timestamp: Current timestamp
            charging: Whether the pump's priority is hot water; None when it cannot say
        """
        reached = temp >= DHW_LEGIONELLA_DETECT and (
            not self.bt7_history or self.bt7_history[-1][1] < DHW_LEGIONELLA_DETECT
        )
        self.bt7_history.append((timestamp, temp))
        charge_was_on = self._charge_start is not None
        self._learn_from_the_charge(temp, timestamp, charging)
        self._follow_the_hygiene_run(temp, timestamp, charging, charge_was_on)
        if reached:
            self.last_legionella_boost = timestamp
            self._reported_hygiene_overdue = False
            _LOGGER.info(
                "Hot water reached %.1f°C at %s: high-temperature cycle seen", temp, timestamp
            )

    def _follow_the_hygiene_run(
        self, temp: float, timestamp: datetime, charging: bool | None, charge_was_on: bool
    ) -> None:
        """A hygiene fallback run counts once it has run its course: the charge it started ended
        with the fallback still asking for heat. Also below DHW_LEGIONELLA_DETECT - that is as hot
        as temporary lux takes the tank, and a run that never counts is run again every cheap
        period."""
        if charging and not charge_was_on:
            self._hygiene_charge = self._hygiene_run
        elif charge_was_on and not charging:
            if charging is False and self._hygiene_charge and self._hygiene_run:
                self.last_hygiene_fallback = timestamp
                _LOGGER.info("Hot-water hygiene fallback ran its course at %.1f°C", temp)
            self._hygiene_charge = False

    def calculate_heating_rate(self) -> float:
        """The DHW heating rate in °C/hour: the learned rate, or the default until there is one.

        A query, not a measurement. Learning happens where the readings arrive
        (_learn_from_the_charge): it used to happen here, so the most recent cycle in
        the 4-hour history was learned again on every call - three calls a cycle, 36 observations
        of one cycle an hour, and the "learned" rate was the last cycle's.
        """
        if self.learned_heating_rate is not None:
            return self.learned_heating_rate
        return DHW_DEFAULT_HEATING_RATE

    def _learn_from_the_charge(
        self, temp: float, timestamp: datetime, charging: bool | None
    ) -> None:
        """Learn the heating rate from each hot-water charge the pump runs - once, when it ends.

        The charge is the pump's own: its priority is hot water from the first reading to the
        reading where it is not. Read off the BT7 curve instead, one of the owner's 53 charges in
        13 days of October 2026 was learned. The rate is BT7's rise over that span, on the absolute
        timeline (aware local datetimes subtract by wall time, an hour off across the clock
        change). A priority that cannot say (unavailable, unknown) ends the charge unlearned.
        """
        if charging is None:
            self._charge_start = None
            return
        if charging:
            if self._charge_start is None:
                self._charge_start = (timestamp.timestamp(), temp)
            return
        if self._charge_start is None:
            return
        start_time, start_temp = self._charge_start
        self._charge_start = None

        duration_hours = (timestamp.timestamp() - start_time) / 3600
        temp_change = temp - start_temp

        if duration_hours > 0.1 and temp_change > 2.0:  # At least 6 min and 2°C change
            calculated_rate = temp_change / duration_hours
            # Same plausibility band that gates the restore path - a rate that cannot be
            # learned must not be loadable from storage either.
            if DHW_HEATING_RATE_MIN <= calculated_rate <= DHW_HEATING_RATE_MAX:
                self._update_learned_rate(calculated_rate)
                _LOGGER.debug(
                    "DHW heating rate calculated: %.1f°C/hour (%.1f°C in %.1f min), "
                    "learned rate: %.1f°C/hour (%d observations)",
                    calculated_rate,
                    temp_change,
                    duration_hours * 60,
                    self.learned_heating_rate or DHW_DEFAULT_HEATING_RATE,
                    self.heating_rate_observations,
                )

    def _update_learned_rate(self, new_rate: float) -> None:
        """Update learned heating rate with weighted average.

        Uses exponential moving average to weight recent observations more heavily
        while still incorporating historical learning. The weight decreases as we
        get more observations, making the rate more stable over time.

        Args:
            new_rate: Newly calculated heating rate (°C/hour)
        """
        if self.learned_heating_rate is None:
            # First observation
            self.learned_heating_rate = new_rate
            self.heating_rate_observations = 1
        else:
            # Weighted average: newer observations have more weight initially,
            # but as we accumulate data, the weight decreases (more stable)
            # Weight formula: 1 / (observations + 1), capped at 0.1 minimum
            weight = max(0.1, 1.0 / (self.heating_rate_observations + 1))
            self.learned_heating_rate = (1 - weight) * self.learned_heating_rate + weight * new_rate
            self.heating_rate_observations += 1

        _LOGGER.debug(
            "DHW learned heating rate updated: %.1f°C/hour (%d observations)",
            self.learned_heating_rate,
            self.heating_rate_observations,
        )

    def get_dhw_state_for_persistence(self) -> dict:
        """Get DHW optimizer state for persistence.

        Returns:
            Dict with state that should be persisted across restarts.
        """
        state = {}
        for key in _PERSISTED_TIMESTAMPS:
            if getattr(self, key):
                state[key] = getattr(self, key).isoformat()
        if self.learned_heating_rate is not None:
            state["learned_heating_rate"] = self.learned_heating_rate
            state["heating_rate_observations"] = self.heating_rate_observations
        return state

    def restore_from_persistence(self, state: dict) -> None:
        """Restore DHW optimizer state from persistence.

        Args:
            state: Dict with persisted state from get_dhw_state_for_persistence()
        """
        # Stored state is UNTRUSTED input. A power loss mid-write, or a hand-edited .storage
        # file, must degrade to defaults - not crash setup, and not poison the scheduler. An
        # unguarded ValueError here aborts all of async_initialize_learning, including the
        # BT7-history recovery that follows.
        for key in _PERSISTED_TIMESTAMPS:
            if key not in state:
                continue
            try:
                restored = datetime.fromisoformat(state[key])
                if restored.tzinfo is None:
                    # Saved with its offset by every release; one without cannot be placed in time.
                    raise ValueError("no UTC offset")
                setattr(self, key, restored)
                _LOGGER.info("Restored %s: %s", key, restored)
            except (ValueError, TypeError) as err:
                _LOGGER.warning("Ignoring unreadable stored %s %r: %s", key, state.get(key), err)

        if "learned_heating_rate" in state:
            restored = self._validated_heating_rate(state["learned_heating_rate"])
            if restored is None:
                _LOGGER.warning(
                    "Ignoring implausible stored DHW heating rate %r - keeping %.1f°C/hour "
                    "(expected %.0f-%.0f°C/hour).",
                    state.get("learned_heating_rate"),
                    self.learned_heating_rate or DHW_DEFAULT_HEATING_RATE,
                    DHW_HEATING_RATE_MIN,
                    DHW_HEATING_RATE_MAX,
                )
            else:
                self.learned_heating_rate = restored
                self.heating_rate_observations = state.get("heating_rate_observations", 1)
                _LOGGER.info(
                    "Restored DHW heating rate: %.1f°C/hour (%d observations)",
                    self.learned_heating_rate,
                    self.heating_rate_observations,
                )

    @staticmethod
    def _validated_heating_rate(value: object) -> float | None:
        """Return `value` if it is a plausible DHW heating rate (°C/h), else None.

        The same band gates a rate LEARNED from BT7 history, so a value that could never
        have been learned must not be loadable from storage either.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        rate = float(value)
        if DHW_HEATING_RATE_MIN <= rate <= DHW_HEATING_RATE_MAX:
            return rate
        return None

    def _cheap_for_the_minimum_run(
        self, current_time: datetime, price_periods: list | None, is_cheap_price: bool
    ) -> bool:
        """Whether every quarter of the next DHW_MIN_RUN_MINUTES is cheap or very cheap.

        A boost started now runs at least that long, so a cheap quarter that ends in five minutes
        is not a good price for it. Without price periods only the current classification is known.
        """
        if not is_cheap_price:
            return False
        if not (price_periods and self.price_analyzer):
            return True
        first = index_containing(price_periods, current_time)
        last = index_containing(
            price_periods,
            after(current_time, timedelta(minutes=DHW_MIN_RUN_MINUTES) - timedelta(seconds=1)),
        )
        if first is None or last is None:
            return False
        return all(
            self.price_analyzer.get_classification_for_period(period) in _CHEAP_CLASSES
            for period in price_periods[first : last + 1]
        )

    def estimate_heating_time(
        self, current_temp: float, target_temp: float, heating_rate: float | None = None
    ) -> float:
        """Estimate time needed to heat DHW from current to target temperature.

        Args:
            current_temp: Current BT7 temperature (°C)
            target_temp: Target BT7 temperature (°C)
            heating_rate: Optional override for heating rate (°C/hour).
                         If None, uses calculated rate from history.

        Returns:
            Estimated heating time in hours.
        """
        if heating_rate is None:
            heating_rate = self.calculate_heating_rate()

        temp_deficit = target_temp - current_temp
        if temp_deficit <= 0:
            return 0.0

        # Defence in depth: this is a divisor. Even with the restore path now validated,
        # never divide by zero or by an implausible rate - a near-zero rate would produce a
        # heat-up estimate of hundreds of hours and make the scheduler heat immediately at
        # any price, forever.
        if heating_rate < DHW_HEATING_RATE_MIN:
            _LOGGER.warning(
                "DHW heating rate %.2f°C/h is below the plausible minimum %.0f°C/h - "
                "using the default %.0f°C/h for this estimate.",
                heating_rate,
                DHW_HEATING_RATE_MIN,
                DHW_DEFAULT_HEATING_RATE,
            )
            heating_rate = DHW_DEFAULT_HEATING_RATE

        hours_needed = temp_deficit / heating_rate
        _LOGGER.debug(
            "DHW heating time estimate: %.1f°C → %.1f°C (Δ%.1f°C) at %.1f°C/h = %.2fh",
            current_temp,
            target_temp,
            temp_deficit,
            heating_rate,
            hours_needed,
        )
        return hours_needed

    async def initialize_from_history(self, hass, bt7_entity_id: str) -> None:
        """Initialize BT7 temperature history from Home Assistant recorder.

        On startup/restart, load past 14 days of BT7 temperature data to:
        1. Check if a high-temp cycle (≥55°C) occurred recently
        2. Auto-detect last Legionella boost without manual tracking
        3. Populate recent bt7_history for the heating-rate estimate

        This makes the system resilient to restarts - we don't lose track of
        Legionella cycles just because Home Assistant rebooted.

        Args:
            hass: Home Assistant instance
            bt7_entity_id: Entity ID for BT7 sensor (e.g., sensor.f750_hot_water_top_bt7)
        """
        try:
            from homeassistant.components import recorder
            from homeassistant.components.recorder import history

            # Get recorder instance
            if not recorder.is_entity_recorded(hass, bt7_entity_id):
                _LOGGER.warning(
                    "BT7 sensor %s not recorded by Home Assistant - cannot load history",
                    bt7_entity_id,
                )
                return

            # Load past 14 days of BT7 temperature data (Legionella tracking window)
            end_time = dt_util.utcnow()
            start_time = end_time - timedelta(days=DHW_LEGIONELLA_MAX_DAYS)

            _LOGGER.debug(
                "Loading BT7 temperature history from %s to %s (%.0f days)",
                start_time,
                end_time,
                DHW_LEGIONELLA_MAX_DAYS,
            )

            # Get state history
            states = await recorder.get_instance(hass).async_add_executor_job(
                history.state_changes_during_period,
                hass,
                start_time,
                end_time,
                bt7_entity_id,
            )

            if not states or bt7_entity_id not in states:
                _LOGGER.info("No BT7 history available for Legionella detection")
                return

            # Process states and populate bt7_history
            state_list = states[bt7_entity_id]
            max_temp_seen = 0.0
            max_temp_time = None
            last_legionella_time = None

            for state in state_list:
                try:
                    temp = float(state.state)
                    # float() reads "nan" and "inf" too: not a temperature, as the adapter refuses it
                    if not math.isfinite(temp):
                        continue
                    timestamp = state.last_changed

                    self.bt7_history.append((timestamp, temp))

                    # Track maximum temperature seen (for logging)
                    if temp > max_temp_seen:
                        max_temp_seen = temp
                        max_temp_time = timestamp

                    # Track most recent time at Legionella threshold
                    # This ensures we get the LATEST boost, not just the highest peak
                    if temp >= DHW_LEGIONELLA_DETECT:
                        if last_legionella_time is None or timestamp > last_legionella_time:
                            last_legionella_time = timestamp

                except (ValueError, TypeError):
                    continue

            _LOGGER.info(
                "Loaded %d BT7 temperature readings from past %.0f days (max: %.1f°C at %s)",
                len(state_list),
                DHW_LEGIONELLA_MAX_DAYS,
                max_temp_seen,
                max_temp_time,
            )

            # If we saw a high-temp cycle (≥55°C) in the past 14 days, record it
            # Use the MOST RECENT time at threshold, not the time of max temperature
            if last_legionella_time:
                hours_ago = (end_time - last_legionella_time).total_seconds() / 3600.0

                if hours_ago <= 24.0 * DHW_LEGIONELLA_MAX_DAYS:  # Within tracking window
                    self.last_legionella_boost = last_legionella_time
                    _LOGGER.info(
                        "Detected previous Legionella boost from history: last at %s (%.1f hours ago, max seen: %.1f°C)",
                        last_legionella_time,
                        hours_ago,
                        max_temp_seen,
                    )

        except Exception as err:
            _LOGGER.error(
                "Failed to load BT7 history for Legionella detection: %s", err, exc_info=True
            )

    def should_start_dhw(
        self,
        current_dhw_temp: float,
        space_heating_demand_kw: float,
        thermal_debt_dm: float,
        indoor_temp: float,
        target_indoor_temp: float,
        outdoor_temp: float,
        price_classification: str,  # "very_cheap", "cheap", "normal", "expensive", "peak"
        current_time: datetime,
        price_periods: list | None = None,  # QuarterPeriod list for window scheduling
        is_volatile: bool = False,  # True if current price run is too brief (<45 min)
        dhw_amount_minutes: float | None = None,  # Current hot water amount from sensor
        weather_forecast: list | None = None,  # WeatherForecastHour list for predictive heating
        record: bool = True,  # False for a read-only refresh, which reports nothing
        cycle: int | None = None,  # the control cycle; else each recorded call is the next one
    ) -> DHWScheduleDecision:
        """Decide if DHW heating should start based on priority rules.

        Uses climate-aware DM thresholds that adapt to local conditions and current temperature.
        Respects price volatility: won't trigger on brief cheap periods (< 45 min).

        Args:
            current_dhw_temp: Current DHW temperature (°C)
            space_heating_demand_kw: Current space heating demand (kW)
            thermal_debt_dm: Current degree minutes
            indoor_temp: Current indoor temperature (°C)
            target_indoor_temp: Target indoor temperature (°C)
            outdoor_temp: Current outdoor temperature (°C)
            price_classification: Current electricity price classification
            current_time: Current datetime
            price_periods: Optional list of QuarterPeriod for window-based scheduling
            is_volatile: True if current price classification run is too brief (<45 min).
                When volatile=True and price is cheap, DHW waits for stable cheap window
                instead of triggering immediately. Matches space heating behavior.
            dhw_amount_minutes: Current hot water amount from NIBE sensor (minutes).
                When scheduling is active and amount >= target, stop heating.
            weather_forecast: Optional list of WeatherForecastHour for predictive pre-heating.
                Used to anticipate cold periods that may cause thermal debt blocking.
            record: False for a read-only refresh, which reports nothing.
            cycle: The control cycle a refusal or deferral is reported for (utils/episode.py);
                without one, each recorded call is the next cycle.

        Returns:
            DHWScheduleDecision with recommendation and abort conditions
        """
        if record:
            self._cycle = self._cycle + 1 if cycle is None else cycle
        self._hygiene_run = False  # set by RULE 2.3 when this cycle's decision is its run

        # One notion of a price, read by every rule: VERY_CHEAP is cheap. RULES 5 and 7 spelled their
        # own lists and left it out - RULE 5 waited through a very cheap night for a dearer cheap
        # quarter, RULE 7 refused a low tank at very cheap that it heated at cheap.
        is_cheap_price = price_classification in ["cheap", "very_cheap"]
        is_stable_cheap = is_cheap_price and not is_volatile
        cheap_for_a_boost = self._cheap_for_the_minimum_run(
            current_time, price_periods, is_cheap_price
        )
        indoor_deficit = target_indoor_temp - indoor_temp

        # Determine DM blocking using shared EmergencyLayer or fallback to local logic
        # Phase 10: EmergencyLayer provides consistent thermal mass-adjusted thresholds
        should_block_for_thermal_debt = False
        dm_block_threshold: float
        dm_abort_threshold: float

        if self.emergency_layer:
            # Use shared EmergencyLayer for consistent thermal debt blocking
            should_block_for_thermal_debt = self.emergency_layer.should_block_dhw(
                thermal_debt_dm, outdoor_temp
            )
            dm_block_threshold, dm_abort_threshold = self.get_dm_block_and_abort_thresholds(
                outdoor_temp
            )
            dm_thresholds = self.emergency_layer.get_adjusted_dm_thresholds(outdoor_temp)

            _LOGGER.debug(
                "DHW using shared EmergencyLayer: should_block=%s, DM=%.0f, outdoor=%.1f°C, "
                "adjusted_warning=%.0f, abort_threshold=%.0f",
                should_block_for_thermal_debt,
                thermal_debt_dm,
                outdoor_temp,
                dm_thresholds["warning"],
                dm_abort_threshold,
            )
        elif self.climate_detector:
            # Fallback to local climate detector
            dm_thresholds = self.climate_detector.get_expected_dm_range(outdoor_temp)
            dm_block_threshold, dm_abort_threshold = self.get_dm_block_and_abort_thresholds(
                outdoor_temp
            )
            should_block_for_thermal_debt = thermal_debt_dm <= dm_block_threshold

            _LOGGER.debug(
                "DHW DM thresholds for %.1f°C (zone: %s): block=%.0f, abort=%.0f",
                outdoor_temp,
                self.climate_detector.zone_info.name,
                dm_block_threshold,
                dm_abort_threshold,
            )
        else:
            # Fallback to fixed thresholds from const.py if climate detector unavailable
            dm_block_threshold, dm_abort_threshold = self.get_dm_block_and_abort_thresholds(
                outdoor_temp
            )
            should_block_for_thermal_debt = thermal_debt_dm <= dm_block_threshold

        # Check if scheduling is active (user configured demand periods)
        upcoming_demand = self._check_upcoming_demand_period(current_time, current_dhw_temp)
        scheduled_min_amount: float | None = (
            upcoming_demand["min_amount_minutes"] if upcoming_demand else None
        )
        within_scheduled_window: bool = False
        hours_until_target: float | None = None

        # What a scheduled window forces: heat while the tank is short of the target temperature
        # and amount AND below MIN_DHW_TARGET_TEMP; from there it leaves the tank to price
        # optimisation, and stops at the target. Lane 1 and RULE 0.5 (a window safety refused,
        # settled later) both read it, so what is owed is what the window would have done.
        temp_target_reached = current_dhw_temp >= self.user_target_temp
        amount_target_reached = (
            dhw_amount_minutes is not None
            and scheduled_min_amount is not None
            and dhw_amount_minutes >= scheduled_min_amount
        )
        target_reached = temp_target_reached or amount_target_reached
        scheduled_heating_due = not target_reached and current_dhw_temp < MIN_DHW_TARGET_TEMP

        if upcoming_demand:
            within_scheduled_window = upcoming_demand["within_scheduled_window"]
            hours_until_target = upcoming_demand["hours_until"]

            _LOGGER.debug(
                "DHW scheduling: availability at %s (%.1fh), min amount %d min, within_scheduled=%s",
                upcoming_demand["availability_time"].strftime("%H:%M"),
                hours_until_target,
                scheduled_min_amount,
                within_scheduled_window,
            )

            # === RULE 0: TWO-LANE SCHEDULING ===
            #
            # LANE 1: Within scheduled window (within_scheduled_window=True)
            #   - PRIORITY: Meet the scheduled target (time-critical)
            #   - If target reached → STOP heating to avoid waste
            #   - If target NOT reached → HEAT NOW (ignore price, schedule is priority)
            #
            # LANE 2: Outside scheduled window (within_scheduled_window=False)
            #   - Normal price optimization continues
            #   - Heat to target temp during cheapest available window
            #   - No blocking, no urgency
            #
            # Calculate heating time estimate
            hours_needed_to_heat = self.estimate_heating_time(
                current_temp=current_dhw_temp,
                target_temp=self.user_target_temp,
            )
            hours_with_buffer = hours_needed_to_heat + DHW_AMOUNT_HEATING_BUFFER

            _LOGGER.debug(
                "DHW scheduling: current %.1f°C → target %.1f°C, "
                "hours_needed %.1fh (+%.1fh buffer = %.1fh), hours_until %.1fh",
                current_dhw_temp,
                self.user_target_temp,
                hours_needed_to_heat,
                DHW_AMOUNT_HEATING_BUFFER,
                hours_with_buffer,
                hours_until_target,
            )

            if within_scheduled_window:
                # === LANE 1: SCHEDULED WINDOW - PRIORITY MODE ===
                #
                # This lane deliberately outranks the thermal-debt block (RULE 1) and the
                # space-heating checks (RULES 2 and 4) - a scheduled shower is one the owner wants -
                # but it does NOT outrank safety (this gate), which it once did.
                unsafe = self.hot_water_unsafe_reason(thermal_debt_dm, indoor_temp)
                if unsafe:
                    # Not cancelled. OWED, and settled once the house is out of danger, even after
                    # the window has closed (see RULE 0.5).
                    self._scheduled_window_owed = True
                    begins = self._safety_refusal.seen(self._cycle, record)
                    (_LOGGER.warning if begins else _LOGGER.debug)(
                        "Scheduled DHW refused for safety: %s. It will be heated as soon as the "
                        "house is safe again.",
                        unsafe,
                    )
                    return DHWScheduleDecision(
                        should_heat=False,
                        priority_reason="DHW_SCHEDULED_BLOCKED_BY_SAFETY",
                        target_temp=self.user_target_temp,
                        max_runtime_minutes=0,
                        abort_conditions=[],
                        for_safety=True,
                        # Best estimate of when the house is safe again; RULE 0.5 heats the moment it
                        # actually happens, whichever comes first.
                        recommended_start_time=self._find_next_dhw_opportunity(
                            current_time=current_time,
                            current_dhw_temp=current_dhw_temp,
                            thermal_debt_dm=thermal_debt_dm,
                            outdoor_temp=outdoor_temp,
                            price_periods=price_periods,
                            blocking_reason="DHW_SCHEDULED_BLOCKED_BY_SAFETY",
                            dm_block_threshold=dm_block_threshold,
                        ),
                    )

                if target_reached:
                    # Target fully reached - STOP heating to avoid waste
                    reason = (
                        f"DHW_SCHEDULED_TARGET_REACHED_TEMP_{current_dhw_temp:.0f}C"
                        if temp_target_reached
                        else f"DHW_SCHEDULED_TARGET_REACHED_{dhw_amount_minutes:.0f}MIN"
                    )
                    _LOGGER.info(
                        "DHW scheduled target reached: temp %.1f°C (target %.1f°C), "
                        "amount %.0f min (target %d min) - stopping",
                        current_dhw_temp,
                        self.user_target_temp,
                        dhw_amount_minutes or 0,
                        scheduled_min_amount or 0,
                    )
                    next_opportunity = self._find_next_dhw_opportunity(
                        current_time=current_time,
                        current_dhw_temp=current_dhw_temp,
                        thermal_debt_dm=thermal_debt_dm,
                        outdoor_temp=outdoor_temp,
                        price_periods=price_periods,
                        blocking_reason=reason,
                        dm_block_threshold=dm_block_threshold,
                    )
                    return DHWScheduleDecision(
                        should_heat=False,
                        priority_reason=reason,
                        target_temp=self.user_target_temp,
                        max_runtime_minutes=0,
                        abort_conditions=[],
                        recommended_start_time=next_opportunity,
                    )
                elif not scheduled_heating_due:
                    # Temp is adequate (≥45°C) - can wait for cheap prices
                    # Fall through to normal price optimization rules
                    _LOGGER.debug(
                        "DHW within scheduled window but adequate (%.1f°C ≥ %.1f°C) - "
                        "normal price optimization continues",
                        current_dhw_temp,
                        MIN_DHW_TARGET_TEMP,
                    )
                    # Continue to normal rules below (wait for cheap prices)
                else:
                    # Target NOT reached AND temp too low
                    # Check if we have time to wait for optimal window
                    _LOGGER.debug(
                        "DHW within scheduled window: temp %.1f°C < %.1f°C, checking optimal window",
                        current_dhw_temp,
                        MIN_DHW_TARGET_TEMP,
                    )

                    # Calculate if we have time to wait
                    can_wait_for_optimal = False
                    optimal_window = None

                    if (
                        price_periods
                        and self.price_analyzer
                        and hours_until_target > hours_with_buffer
                    ):
                        # Find cheapest window within remaining time (leave buffer for emergencies)
                        search_horizon = hours_until_target - hours_with_buffer

                        optimal_window = self.price_analyzer.find_cheapest_window(
                            current_time=current_time,
                            price_periods=price_periods,
                            duration_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                            lookahead_hours=max(search_horizon, 0.5),  # At least 30 min lookahead
                        )

                        if optimal_window:
                            # Check if waiting is worth it (significant savings AND reachable in time)
                            # Get current price for comparison
                            index = index_containing(price_periods, current_time)
                            current_quarter_price = (
                                price_periods[index].price if index is not None else None
                            )

                            # `is not None`, NOT truthiness (0.00 is a real Nordic price), and the
                            # ratio is taken against the MAGNITUDE - `(current - optimal) / current`
                            # inverts on negative prices. See price_savings_fraction.
                            price_savings_pct = price_savings_fraction(
                                current_quarter_price, optimal_window.avg_price
                            )

                            if price_savings_pct is not None:
                                # Can wait if:
                                # 1. Savings significant (≥15%)
                                # 2. Optimal window reachable (time_to_window + heat_time < time_until_target)
                                time_to_complete = optimal_window.hours_until + hours_with_buffer

                                if (
                                    price_savings_pct >= DHW_OPTIMAL_WINDOW_MIN_SAVINGS
                                    and time_to_complete < hours_until_target
                                ):
                                    can_wait_for_optimal = True

                                    _LOGGER.info(
                                        "DHW within scheduled: temp low but waiting for optimal window - "
                                        "%.1f%% savings (%.1före→%.1före), window in %.1fh, target in %.1fh",
                                        price_savings_pct * 100,
                                        current_quarter_price,
                                        optimal_window.avg_price,
                                        optimal_window.hours_until,
                                        hours_until_target,
                                    )

                    # Decision: Wait for optimal window or heat now?
                    if can_wait_for_optimal and optimal_window:
                        # Check if optimal window is NOW (within 15 min)
                        if optimal_window.hours_until <= DHW_OPTIMAL_WINDOW_MIN_TIME_BUFFER:
                            # We're in the optimal window - heat NOW
                            _LOGGER.info(
                                "DHW within scheduled: IN optimal window now (%.1före) - heating",
                                optimal_window.avg_price,
                            )
                            reason = f"DHW_SCHEDULED_OPTIMAL_Q{optimal_window.quarters[0]}_@{optimal_window.avg_price:.1f}öre"
                        else:
                            # Wait for upcoming optimal window
                            _LOGGER.info(
                                "DHW within scheduled: waiting for optimal window at %s (%.1fh away, %.1före)",
                                optimal_window.start_time.strftime("%H:%M"),
                                optimal_window.hours_until,
                                optimal_window.avg_price,
                            )
                            return DHWScheduleDecision(
                                should_heat=False,
                                priority_reason=f"DHW_SCHEDULED_WAITING_OPTIMAL_{optimal_window.hours_until:.1f}H_@{optimal_window.avg_price:.1f}",
                                target_temp=self.user_target_temp,
                                max_runtime_minutes=0,
                                abort_conditions=[],
                                recommended_start_time=optimal_window.start_time,
                            )
                    else:
                        # No optimal window or not worth waiting
                        # BUT: Never heat at PEAK prices (unless critically low)
                        if (
                            price_classification == "peak"
                            and current_dhw_temp >= DHW_SAFETY_CRITICAL
                        ):
                            next_non_peak = self._find_next_non_peak_window(
                                current_time, price_periods
                            )
                            (
                                _LOGGER.warning
                                if self._peak_deferral.seen(self._cycle, record)
                                else _LOGGER.debug
                            )(
                                "DHW scheduled deadline approaching but PEAK price - deferring. "
                                "Temp: %.1f°C, deadline: %.1fh away. May miss scheduled demand. "
                                "Next non-peak: %s",
                                current_dhw_temp,
                                hours_until_target,
                                (next_non_peak.strftime("%H:%M") if next_non_peak else "unknown"),
                            )
                            return DHWScheduleDecision(
                                should_heat=False,
                                priority_reason="DHW_PEAK_AVOIDED_SCHEDULED",
                                target_temp=self.user_target_temp,
                                max_runtime_minutes=0,
                                abort_conditions=[],
                                recommended_start_time=next_non_peak,
                            )

                        # Heat NOW (priority) - not PEAK price
                        if optimal_window:
                            # Get current price for logging
                            index = (
                                index_containing(price_periods, current_time)
                                if price_periods
                                else None
                            )
                            current_quarter_price = (
                                price_periods[index].price if index is not None else None
                            )

                            _LOGGER.info(
                                "DHW within scheduled: savings insufficient (%.1f%%) or not enough time - heating NOW (priority)",
                                (
                                    (
                                        (current_quarter_price - optimal_window.avg_price)
                                        / current_quarter_price
                                        * 100
                                    )
                                    if current_quarter_price
                                    else 0
                                ),
                            )
                        else:
                            _LOGGER.info(
                                "DHW within scheduled: temp too low (%.1f°C < %.1f°C), no optimal window - heating NOW (priority)",
                                current_dhw_temp,
                                MIN_DHW_TARGET_TEMP,
                            )

                        reason = f"DHW_SCHEDULED_PRIORITY_{hours_until_target:.1f}H"

                    # Heat NOW (either in optimal window or priority override)
                    return DHWScheduleDecision(
                        should_heat=True,
                        priority_reason=reason,
                        target_temp=self.user_target_temp,
                        max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                        # The safety gate that let this cycle start, and nothing else. Anything
                        # narrower would abort it in the state it was permitted to begin in.
                        abort_conditions=self.scheduled_dhw_abort_conditions(),
                        recommended_start_time=(
                            current_time if not optimal_window else optimal_window.start_time
                        ),
                        for_schedule=True,
                    )
            else:
                # === LANE 2: OUTSIDE SCHEDULED WINDOW - NORMAL OPTIMIZATION ===
                # Check if we need to START heating soon to meet the upcoming target
                if hours_until_target <= hours_with_buffer:
                    _LOGGER.info(
                        "DHW timing urgent: Need %.1fh to heat %.1f°C → %.1f°C, "
                        "only %.1fh until target - transitioning to scheduled mode",
                        hours_needed_to_heat,
                        current_dhw_temp,
                        self.user_target_temp,
                        hours_until_target,
                    )
                    # Fall through to normal price optimization, but with urgency noted
                else:
                    _LOGGER.debug(
                        "DHW timing OK: %.1fh until target, only need %.1fh to heat - "
                        "normal price optimization continues",
                        hours_until_target,
                        hours_with_buffer,
                    )
                # Continue to normal rules below (LANE 2 = normal optimization)

        # === RULE 0.5: A SCHEDULED WINDOW THAT SAFETY REFUSED, SETTLED ===
        #
        # When safety refuses a scheduled window (LANE 1), the shower is OWED, not cancelled. Once
        # the house is safe again, heat it now - even after the window has closed and even though the
        # ordinary thermal-debt block below would refuse it - carrying the window's own priority.
        # What is owed is what the window would have done (scheduled_heating_due), no more. Settled
        # on the target alone, the debt never cleared for a target above the pump's luxury stop,
        # where temporary lux ends (the options allow up to DHW_MAX_TEMP; see const.py, Legionella),
        # and forced lux at any price on every cycle, indefinitely.
        if self._scheduled_window_owed:
            if not scheduled_heating_due:
                # Settled - by this rule, or by the pump's own schedule. Either way, nothing is owed.
                self._scheduled_window_owed = False
            elif self.hot_water_unsafe_reason(thermal_debt_dm, indoor_temp) is None:
                _LOGGER.info(
                    "Resuming the scheduled DHW that safety refused: house is safe again "
                    "(DM %.0f, indoor %.1f°C)",
                    thermal_debt_dm,
                    indoor_temp,
                )
                return DHWScheduleDecision(
                    should_heat=True,
                    priority_reason="DHW_SCHEDULED_RETRY_AFTER_SAFETY",
                    target_temp=self.user_target_temp,
                    max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                    abort_conditions=self.scheduled_dhw_abort_conditions(),
                    recommended_start_time=current_time,
                )
            # Still unsafe: keep the debt on the books and fall through to the ordinary rules,
            # which will refuse for thermal debt anyway.

        # === RULE 1: CRITICAL THERMAL DEBT - NEVER START DHW ===
        if should_block_for_thermal_debt:
            _LOGGER.debug(
                "DHW blocked by RULE 1 (thermal debt): DM=%.0f ≤ %.0f (outdoor: %.1f°C)",
                thermal_debt_dm,
                dm_block_threshold,
                outdoor_temp,
            )
            # Find next opportunity using centralized logic
            next_opportunity = self._find_next_dhw_opportunity(
                current_time=current_time,
                current_dhw_temp=current_dhw_temp,
                thermal_debt_dm=thermal_debt_dm,
                outdoor_temp=outdoor_temp,
                price_periods=price_periods,
                blocking_reason="CRITICAL_THERMAL_DEBT",
                dm_block_threshold=dm_block_threshold,
            )

            return DHWScheduleDecision(
                should_heat=False,
                priority_reason="CRITICAL_THERMAL_DEBT",
                target_temp=self.user_target_temp,
                max_runtime_minutes=0,
                abort_conditions=[],
                recommended_start_time=next_opportunity,
                for_safety=True,
            )

        # === RULE 2: SPACE HEATING EMERGENCY - HOUSE TOO COLD ===
        # The one rule between an ordinary boost and the room. It refuses the start here and,
        # decided again on the next cycle, stops a running boost: there is no second, stricter test
        # in the abort conditions to disagree with it. (There was - `indoor_temp < target - 0.5` at
        # any outdoor temperature - so at 0 C and above a boost started in a room that low was
        # aborted five minutes later and restarted an hour on, a compressor start and stop each
        # time.) Below the safety floor nothing ordinary runs at any outdoor temperature: the
        # scheduled window, which outranks this rule, stops there too.
        if self.hot_water_unsafe_reason(thermal_debt_dm, indoor_temp) is not None or (
            indoor_deficit > DHW_SPACE_HEATING_DEFICIT_THRESHOLD
            and outdoor_temp < DHW_SPACE_HEATING_OUTDOOR_THRESHOLD
        ):
            # Find next opportunity using centralized logic
            next_opportunity = self._find_next_dhw_opportunity(
                current_time=current_time,
                current_dhw_temp=current_dhw_temp,
                thermal_debt_dm=thermal_debt_dm,
                outdoor_temp=outdoor_temp,
                price_periods=price_periods,
                blocking_reason="SPACE_HEATING_EMERGENCY",
                dm_block_threshold=dm_block_threshold,
            )

            return DHWScheduleDecision(
                should_heat=False,
                priority_reason="SPACE_HEATING_EMERGENCY",
                target_temp=self.user_target_temp,
                max_runtime_minutes=0,
                abort_conditions=[],
                recommended_start_time=next_opportunity,
                for_safety=True,
            )

        # === RULE 3: DHW SAFETY MINIMUM - MUST HEAT (Limited) ===
        # Safety minimum: Heat below 30°C BUT defer if:
        # - Price is expensive/peak AND thermal debt is NOT concerning
        # - This prevents peak billing hits when DHW can wait and space heating is healthy
        if current_dhw_temp < DHW_SAFETY_MIN:
            # Check if we should defer due to peak pricing + thermal debt
            # Only defer if temp is still safe (20-30°C range) and not critically low
            can_defer_for_peak = (
                current_dhw_temp >= DHW_SAFETY_CRITICAL  # Not critically low (>= 20°C)
                and price_classification in ["expensive", "peak"]  # High cost period
                and thermal_debt_dm > (dm_block_threshold + 20)  # DM healthy enough to defer
            )

            if can_defer_for_peak:
                # Find optimal window to heat during cheaper period
                # This prevents just "waiting and hoping" - actively schedule for best price
                if price_periods and self.price_analyzer:
                    lookahead_hours = self._get_lookahead_hours(current_time)
                    optimal_window = self.price_analyzer.find_cheapest_window(
                        current_time=current_time,
                        price_periods=price_periods,
                        duration_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                        lookahead_hours=lookahead_hours,
                    )

                    if optimal_window and optimal_window.hours_until <= 0.17:  # Within 10 min
                        # Optimal window is NOW - heat immediately despite expensive current price
                        _LOGGER.info(
                            "DHW safety: In optimal window at %s (%.1före/kWh) - heating now",
                            optimal_window.start_time.strftime("%H:%M"),
                            optimal_window.avg_price,
                        )
                        return DHWScheduleDecision(
                            should_heat=True,
                            priority_reason=f"DHW_SAFETY_WINDOW_Q{optimal_window.quarters[0]}_@{optimal_window.avg_price:.1f}öre",
                            target_temp=DHW_SAFETY_MIN,
                            max_runtime_minutes=DHW_SAFETY_RUNTIME_MINUTES,
                            abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                            recommended_start_time=optimal_window.start_time,
                            for_safety=True,
                        )
                    elif optimal_window:
                        # Wait for upcoming cheap window
                        _LOGGER.info(
                            "DHW safety defer: temp %.1f°C (safe >= %.1f°C), next window at %s (%.1fh, %.1före/kWh)",
                            current_dhw_temp,
                            DHW_SAFETY_CRITICAL,
                            optimal_window.start_time.strftime("%H:%M"),
                            optimal_window.hours_until,
                            optimal_window.avg_price,
                        )
                        return DHWScheduleDecision(
                            should_heat=False,
                            priority_reason=f"DHW_SAFETY_WAITING_WINDOW_IN_{optimal_window.hours_until:.1f}H_@{optimal_window.avg_price:.1f}",
                            target_temp=self.user_target_temp,
                            max_runtime_minutes=0,
                            abort_conditions=[],
                            recommended_start_time=optimal_window.start_time,
                        )

                # No optimal window found - just defer (fallback to old behavior)
                _LOGGER.info(
                    "DHW safety minimum defer: temp %.1f°C (safe >= %.1f°C), price=%s, DM=%.0f. "
                    "Waiting for better price to avoid peak billing.",
                    current_dhw_temp,
                    DHW_SAFETY_CRITICAL,
                    price_classification,
                    thermal_debt_dm,
                )
                # Find next opportunity using centralized logic
                next_opportunity = self._find_next_dhw_opportunity(
                    current_time=current_time,
                    current_dhw_temp=current_dhw_temp,
                    thermal_debt_dm=thermal_debt_dm,
                    outdoor_temp=outdoor_temp,
                    price_periods=price_periods,
                    blocking_reason="DHW_SAFETY_DEFERRED_PEAK_PRICE",
                    dm_block_threshold=dm_block_threshold,
                )

                return DHWScheduleDecision(
                    should_heat=False,
                    priority_reason="DHW_SAFETY_DEFERRED_PEAK_PRICE",
                    target_temp=self.user_target_temp,
                    max_runtime_minutes=0,
                    abort_conditions=[],
                    recommended_start_time=next_opportunity,
                )

            # Otherwise heat immediately (critically low or good price)
            # SMART TWO-TIER STRATEGY:
            # - Emergency heating: Heat to DHW_SAFETY_MIN (30°C) to get safe quickly
            # - Full heating: Wait for cheap prices to heat to user target
            # This prevents wasting money heating to full temp during expensive periods
            return DHWScheduleDecision(
                should_heat=True,
                priority_reason="DHW_SAFETY_MINIMUM",
                target_temp=DHW_SAFETY_MIN,  # Only heat to safe level, not full target
                max_runtime_minutes=DHW_SAFETY_RUNTIME_MINUTES,
                abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                recommended_start_time=None,  # Heating now - no future time needed
                for_safety=True,
            )

        # === RULE 2.6: NEVER HEAT AT PEAK PRICES ===
        # If we reach here, DHW temp >= safety minimum (30°C) - safe to defer
        # Exception: Critical safety (< 20°C) already handled by RULE 3 above
        if price_classification == "peak" and current_dhw_temp >= DHW_SAFETY_CRITICAL:
            next_non_peak = self._find_next_non_peak_window(current_time, price_periods)
            _LOGGER.info(
                "DHW deferred: PEAK pricing active, temp %.1f°C is safe. "
                "Next non-peak opportunity: %s",
                current_dhw_temp,
                next_non_peak.strftime("%H:%M") if next_non_peak else "unknown",
            )
            return DHWScheduleDecision(
                should_heat=False,
                priority_reason="DHW_PEAK_AVOIDED",
                target_temp=self.user_target_temp,
                max_runtime_minutes=0,
                abort_conditions=[],
                recommended_start_time=next_non_peak,
            )

        # === RULE 2.3: HYGIENE FALLBACK ===
        #
        # Hygiene is NIBE's own periodic increase (menu 2.9.1 F-series / 2.4 S-series; factory every
        # 14 days to 55 C with compressor and immersion heater) - on the owner's F750 every 14-17
        # days to 56.2-56.3 C on BT7, April-October 2026. EffektGuard cannot see or block it
        # (myuplink excludes 47050/47051); it sees the cycle when BT7 reaches DHW_LEGIONELLA_DETECT.
        #
        # The fallback runs only when that cycle is overdue - DHW_LEGIONELLA_OVERDUE_DAYS without
        # one or a fallback run - so it never doubles the pump's own: one temporary-lux run in a
        # stable cheap period. Lux heats to the pump's luxury stop temperature, not to
        # DHW_LEGIONELLA_PREVENT_TEMP: on the owner's F750 54.3-55.3 C on BT7 (54.3-54.9 on BT6, the
        # control sensor), with the immersion heater. A run that has run its course counts, also
        # below DHW_LEGIONELLA_DETECT (_follow_the_hygiene_run): due after 14 days and never seen to
        # finish, it ran in ~120 cheap periods April-October 2026, ~90 kWh of electric heat.
        days_since_legionella = None
        if self.last_legionella_boost:
            days_since_legionella = (
                seconds_between(self.last_legionella_boost, current_time) / 86400.0
            )
        last_hygiene = max(
            (t for t in (self.last_legionella_boost, self.last_hygiene_fallback) if t), default=None
        )
        fallback_due = last_hygiene is None or (
            seconds_between(last_hygiene, current_time) / 86400.0 >= DHW_LEGIONELLA_OVERDUE_DAYS
        )

        if (
            days_since_legionella is not None
            and days_since_legionella >= DHW_LEGIONELLA_OVERDUE_DAYS
        ):
            (_LOGGER.debug if self._reported_hygiene_overdue else _LOGGER.warning)(
                "No hot-water temperature above %.0f C observed for %.0f days. NIBE's periodic "
                "increase (menu 2.9.1 on F-series, 2.4 on S-series) normally runs every %.0f days "
                "and is enabled from the factory - check that it is still activated on the pump. "
                "Until it runs, EffektGuard heats the tank with temporary lux in a stable cheap "
                "period every %.0f days, to the pump's luxury stop temperature.",
                DHW_LEGIONELLA_DETECT,
                days_since_legionella,
                DHW_LEGIONELLA_MAX_DAYS,
                DHW_LEGIONELLA_OVERDUE_DAYS,
            )
            self._reported_hygiene_overdue = True

        if fallback_due:
            if is_stable_cheap and cheap_for_a_boost:
                _LOGGER.info(
                    "DHW hygiene fallback: no high-temperature cycle for %s days (overdue at %.0f), "
                    "stable cheap period - temporary lux to the pump's luxury stop",
                    (
                        f"{days_since_legionella:.1f}"
                        if days_since_legionella is not None
                        else "unknown"
                    ),
                    DHW_LEGIONELLA_OVERDUE_DAYS,
                )
                self._hygiene_run = True
                return DHWScheduleDecision(
                    should_heat=True,
                    priority_reason="DHW_HYGIENE_BOOST",
                    target_temp=DHW_LEGIONELLA_PREVENT_TEMP,
                    max_runtime_minutes=DHW_EXTENDED_RUNTIME_MINUTES,
                    abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                    recommended_start_time=None,  # Heating now - no future time needed
                )
            _LOGGER.debug(
                "DHW hygiene fallback pending: waiting for a stable cheap period (current: %s, "
                "volatile: %s)",
                price_classification,
                is_volatile,
            )

        # === RULE 2.5: COMPLETE EMERGENCY HEATING TO COMFORT LEVEL ===
        # After emergency heating reached DHW_SAFETY_MIN (30°C), complete to comfort level
        # during stable cheap prices. This is the second phase of two-tier emergency heating.
        if (
            DHW_SAFETY_MIN <= current_dhw_temp < MIN_DHW_TARGET_TEMP  # In 30-45°C range
            and is_stable_cheap  # Wait for stable cheap prices (not volatile)
            and cheap_for_a_boost  # ... that last the minimum run: stable counts the run behind too
        ):
            _LOGGER.info(
                "DHW completing emergency heating: %.1f°C → %.1f°C during stable cheap period",
                current_dhw_temp,
                self.user_target_temp,
            )
            return DHWScheduleDecision(
                should_heat=True,
                priority_reason="DHW_COMPLETE_EMERGENCY_HEATING",
                target_temp=self.user_target_temp,
                max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                recommended_start_time=None,  # Heating now - no future time needed
            )

        # === RULE 4: HIGH SPACE HEATING DEMAND - DELAY DHW ===
        # NOTE: Legionella prevention is handled by NIBE automatically
        # We monitor when it happens (update_bt7_temperature) but don't trigger it
        # to avoid waste (NIBE runs on fixed schedule regardless of our triggers)
        if (
            space_heating_demand_kw > SPACE_HEATING_DEMAND_HIGH_THRESHOLD
            and thermal_debt_dm < DM_THRESHOLD_START
        ):
            # Find next opportunity using centralized logic
            next_opportunity = self._find_next_dhw_opportunity(
                current_time=current_time,
                current_dhw_temp=current_dhw_temp,
                thermal_debt_dm=thermal_debt_dm,
                outdoor_temp=outdoor_temp,
                price_periods=price_periods,
                blocking_reason="HIGH_SPACE_HEATING_DEMAND",
                dm_block_threshold=dm_block_threshold,
            )

            return DHWScheduleDecision(
                should_heat=False,
                priority_reason="HIGH_SPACE_HEATING_DEMAND",
                target_temp=self.user_target_temp,
                max_runtime_minutes=0,
                abort_conditions=[],
                recommended_start_time=next_opportunity,
            )

        # === RULE 4.7: PREDICTIVE PRE-HEATING TO AVOID PEAK ===
        # If the price is cheap for the whole minimum run AND an upcoming PEAK period would force us
        # to heat during peak (due to predicted thermal debt + DHW cooling), pre-heat NOW
        if cheap_for_a_boost:
            should_preheat, preheat_reason = self._should_preheat_to_avoid_peak(
                current_time=current_time,
                current_dhw_temp=current_dhw_temp,
                current_dm=thermal_debt_dm,
                outdoor_temp=outdoor_temp,
                price_periods=price_periods,
                weather_forecast=weather_forecast,
                dm_block_threshold=dm_block_threshold,
            )

            if should_preheat:
                _LOGGER.info(
                    "DHW predictive pre-heating: %s (temp: %.1f°C, DM: %.0f, price: %s)",
                    preheat_reason,
                    current_dhw_temp,
                    thermal_debt_dm,
                    price_classification,
                )
                return DHWScheduleDecision(
                    should_heat=True,
                    priority_reason=preheat_reason,
                    target_temp=self.user_target_temp,
                    max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                    abort_conditions=[
                        f"thermal_debt < {dm_abort_threshold:.0f}",
                        f"dhw_temp >= {self.user_target_temp}",
                    ],
                    recommended_start_time=None,  # Heating now
                )

        # === RULE 5: NORMAL PRICE OPTIMIZATION (LANE 2) ===
        # This is LANE 2 behavior - normal price optimization when:
        # - NOT within scheduled window (RULE 0 handles that as LANE 1)
        # - NOT approaching deadline (Lane 1 opens early enough for that)
        #
        # Logic: Heat to target temp during cheapest available window
        # If DHW is adequate (≥45°C), wait for CHEAP prices

        if current_dhw_temp >= MIN_DHW_TARGET_TEMP and not is_cheap_price:
            _LOGGER.info(
                "DHW: Adequate (%.1f°C ≥ %.1f°C), price %s - waiting for cheap",
                current_dhw_temp,
                MIN_DHW_TARGET_TEMP,
                price_classification,
            )
            # Find next cheap opportunity
            next_opportunity = self._find_next_dhw_opportunity(
                current_time=current_time,
                current_dhw_temp=current_dhw_temp,
                thermal_debt_dm=thermal_debt_dm,
                outdoor_temp=outdoor_temp,
                price_periods=price_periods,
                blocking_reason=f"DHW_ADEQUATE_WAITING_CHEAP_{price_classification.upper()}",
                dm_block_threshold=dm_block_threshold,
            )
            return DHWScheduleDecision(
                should_heat=False,
                priority_reason=f"DHW_ADEQUATE_WAITING_CHEAP_{price_classification.upper()}",
                target_temp=self.user_target_temp,
                max_runtime_minutes=0,
                abort_conditions=[],
                recommended_start_time=next_opportunity,
            )

        # Find the absolute cheapest window first, then check if we should heat
        optimal_window = None  # Initialize to None for fallback logic

        if current_dhw_temp < (self.user_target_temp + 5.0):
            # Use window-based scheduling if price data available
            if price_periods and self.price_analyzer:
                lookahead_hours = self._get_lookahead_hours(current_time)
                optimal_window = self.price_analyzer.find_cheapest_window(
                    current_time=current_time,
                    price_periods=price_periods,
                    duration_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                    lookahead_hours=lookahead_hours,
                )

                if optimal_window is None:
                    # No price data - only heat during stable cheap periods if needed
                    if (
                        is_stable_cheap
                        and cheap_for_a_boost
                        and current_dhw_temp < DEFAULT_DHW_TARGET_TEMP
                    ):
                        return DHWScheduleDecision(
                            should_heat=True,
                            priority_reason="CHEAP_NO_WINDOW_DATA",
                            target_temp=self.user_target_temp + DHW_PREHEAT_TARGET_OFFSET,
                            max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                            abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                            recommended_start_time=None,  # Heating now - no future time needed
                        )

                # STEP 1: Check if we're in the optimal window (within 15 min of start)
                # Use 15 min buffer to accommodate 15-minute coordinator cycle
                # This ensures we catch the window even if update happens at 3:45, 3:50, or 3:55
                elif optimal_window.hours_until <= 0.25:  # 15 minutes
                    # This is the optimal time! Heat regardless of spare capacity
                    # Trust the window optimizer - it found the absolute cheapest period
                    # RULE 1 already protects against critical thermal debt
                    _LOGGER.info(
                        "DHW: Heating in optimal window at %s (%.1före/kWh), DM=%.0f",
                        optimal_window.start_time.strftime("%H:%M"),
                        optimal_window.avg_price,
                        thermal_debt_dm,
                    )
                    return DHWScheduleDecision(
                        should_heat=True,
                        priority_reason=f"OPTIMAL_WINDOW_Q{optimal_window.quarters[0]}_@{optimal_window.avg_price:.1f}öre",
                        target_temp=min(
                            self.user_target_temp + DHW_PREHEAT_TARGET_OFFSET, DHW_MAX_TEMP
                        ),
                        max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                        abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                        recommended_start_time=optimal_window.start_time,
                    )

                # Wait for better window ahead (if DHW still comfortable)
                # Require window to be at least 10 min away to prevent premature activation
                elif current_dhw_temp >= MIN_DHW_TARGET_TEMP:  # ✅ FIXED - Changed from > to >=
                    _LOGGER.info(
                        "DHW: Comfortable (%.1f°C ≥ %.1f°C), waiting for optimal window at %s (%.1fh, %.1före/kWh)",
                        current_dhw_temp,
                        MIN_DHW_TARGET_TEMP,
                        optimal_window.start_time.strftime("%H:%M"),
                        optimal_window.hours_until,
                        optimal_window.avg_price,
                    )
                    return DHWScheduleDecision(
                        should_heat=False,
                        priority_reason=f"WAITING_OPTIMAL_WINDOW_IN_{optimal_window.hours_until:.1f}H_@{optimal_window.avg_price:.1f}",
                        target_temp=self.user_target_temp,
                        max_runtime_minutes=0,
                        abort_conditions=[],
                        recommended_start_time=optimal_window.start_time,
                    )

            # Fallback: No price data AND no optimal window ahead
            # Heat now if DHW getting low and price is stable cheap
            # Only use this fallback when we don't have a better window to wait for
            if (
                not price_periods  # No price data available
                and is_stable_cheap  # Stable cheap (not volatile)
                and current_dhw_temp < DEFAULT_DHW_TARGET_TEMP
            ):
                return DHWScheduleDecision(
                    should_heat=True,
                    priority_reason="CHEAP_ELECTRICITY_OPPORTUNITY",
                    target_temp=min(
                        self.user_target_temp + DHW_PREHEAT_TARGET_OFFSET, DHW_MAX_TEMP
                    ),
                    max_runtime_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                    abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                    recommended_start_time=None,  # Heating now - no future time needed
                )

        # === RULE 7: COMFORT HEATING (DHW GETTING LOW) ===
        # A tank below the minimum target is topped up only at a good price: cheap or very cheap for
        # the whole minimum run (owner, 2026-10-23: "we don't want to heat when the price isn't
        # good"). Otherwise it waits - the scheduled windows (RULE 0) still heat before the owner's
        # hot-water times at any price, RULE 3 a tank below DHW_SAFETY_MIN, and the pump's own
        # control a tank below its start temperature. Waiting, it says so: the tank is not adequate.
        if current_dhw_temp < MIN_DHW_TARGET_TEMP:
            if not cheap_for_a_boost:
                return DHWScheduleDecision(
                    should_heat=False,
                    priority_reason="DHW_COMFORT_WAITING_CHEAP",
                    target_temp=self.user_target_temp,
                    max_runtime_minutes=0,
                    abort_conditions=[],
                    recommended_start_time=self._find_next_dhw_opportunity(
                        current_time=current_time,
                        current_dhw_temp=current_dhw_temp,
                        thermal_debt_dm=thermal_debt_dm,
                        outdoor_temp=outdoor_temp,
                        price_periods=price_periods,
                        blocking_reason="DHW_COMFORT_WAITING_CHEAP",
                        dm_block_threshold=dm_block_threshold,
                    ),
                )
            _LOGGER.info(
                "DHW comfort heating: %.1f°C < %.1f°C, price %s - heating to MIN_DHW_TARGET_TEMP",
                current_dhw_temp,
                MIN_DHW_TARGET_TEMP,
                price_classification,
            )
            return DHWScheduleDecision(
                should_heat=True,
                priority_reason=f"DHW_COMFORT_LOW_{price_classification.upper()}",
                target_temp=self.user_target_temp,
                max_runtime_minutes=DHW_SAFETY_RUNTIME_MINUTES,
                abort_conditions=[f"thermal_debt < {dm_abort_threshold:.0f}"],
                recommended_start_time=None,  # Heating now - no future time needed
            )

        # === RULE 8: ALL CONDITIONS FAIL - DON'T HEAT ===
        # Find next opportunity using centralized logic
        next_opportunity = self._find_next_dhw_opportunity(
            current_time=current_time,
            current_dhw_temp=current_dhw_temp,
            thermal_debt_dm=thermal_debt_dm,
            outdoor_temp=outdoor_temp,
            price_periods=price_periods,
            blocking_reason="DHW_ADEQUATE",
            dm_block_threshold=dm_block_threshold,
        )

        return DHWScheduleDecision(
            should_heat=False,
            priority_reason="DHW_ADEQUATE",
            target_temp=self.user_target_temp,
            max_runtime_minutes=0,
            abort_conditions=[],
            recommended_start_time=next_opportunity,
        )

    def _get_lookahead_hours(self, current_time: datetime) -> float:
        """Calculate how far ahead to look for cheap DHW windows.

        Uses shared PriceAnalyzer.calculate_lookahead_hours() for consistent
        behavior with space heating optimization.

        Args:
            current_time: Current datetime

        Returns:
            Hours to look ahead (1-24h range)
        """
        next_demand = self._check_upcoming_demand_period(current_time)

        # Calculate hours until availability if demand period exists
        next_demand_hours = None
        if next_demand:
            next_demand_hours = max(0, next_demand["hours_until"])

        if self.price_analyzer:
            return self.price_analyzer.calculate_lookahead_hours(
                heating_type="dhw",
                next_demand_hours=next_demand_hours,
            )

        # Fallback if no price_analyzer
        if next_demand_hours is not None:
            return max(1.0, min(next_demand_hours, 24.0))
        return 24.0

    def _estimate_dm_recovery_time(
        self, current_dm: float, target_dm: float, outdoor_temp: float
    ) -> float:
        """Estimate hours until DM recovers to target level.

        Delegates to shared estimate_dm_recovery_time() in thermal_layer.py
        for consistent behavior with space heating optimization.

        Args:
            current_dm: Current degree minutes value (negative)
            target_dm: Target DM to reach (less negative)
            outdoor_temp: Current outdoor temperature for recovery rate

        Returns:
            Estimated hours until recovery (minimum 0.5h, maximum 12h)
        """
        return estimate_dm_recovery_time(current_dm, target_dm, outdoor_temp)

    def _find_next_dhw_opportunity(
        self,
        current_time: datetime,
        current_dhw_temp: float,
        thermal_debt_dm: float,
        outdoor_temp: float,
        price_periods: list | None,
        blocking_reason: str,
        dm_block_threshold: float,
    ) -> datetime:
        """Find next time DHW can safely heat.

        Combines multiple factors to determine earliest safe opportunity:
        - Thermal debt recovery time
        - Cheap price windows
        - Temperature cooling rate
        - Blocking condition resolution

        Args:
            current_time: Current datetime
            current_dhw_temp: Current DHW temperature
            thermal_debt_dm: Current degree minutes
            outdoor_temp: Current outdoor temperature
            price_periods: Price data for window finding
            blocking_reason: Why DHW is currently blocked
            dm_block_threshold: DM threshold for DHW blocking

        Returns:
            Earliest safe opportunity datetime
        """
        # The three inputs have different semantics and must not be mixed
        # with a plain min(): thermal-debt recovery is a HARD constraint
        # (lower bound), the cheap window is a preference (candidate), and
        # the cooling estimate is a deadline (upper bound). Taking the
        # earliest could recommend heating before safety allows it.

        # 1. Hard constraint: no DHW before thermal debt has recovered
        earliest_allowed = current_time
        if thermal_debt_dm < dm_block_threshold:
            recovery_hours = self._estimate_dm_recovery_time(
                current_dm=thermal_debt_dm,
                target_dm=dm_block_threshold + DM_RECOVERY_SAFETY_BUFFER,
                outdoor_temp=outdoor_temp,
            )
            earliest_allowed = after(current_time, timedelta(hours=recovery_hours))

        # 2. Preference: the next cheap price window (candidate start)
        candidate = None
        if price_periods and self.price_analyzer:
            lookahead_hours = self._get_lookahead_hours(current_time)
            cheap_window = self.price_analyzer.find_cheapest_window(
                current_time=current_time,
                price_periods=price_periods,
                duration_minutes=DHW_NORMAL_RUNTIME_MINUTES,
                lookahead_hours=lookahead_hours,
            )
            if cheap_window:
                candidate = cheap_window.start_time

        # 3. Deadline: when cooling makes heating necessary regardless of price
        deadline = None
        temp_margin = current_dhw_temp - MIN_DHW_TARGET_TEMP
        if temp_margin > 0:
            hours_until_low = temp_margin / DHW_COOLING_RATE
            deadline = after(current_time, timedelta(hours=hours_until_low))

        if candidate is None and deadline is None and earliest_allowed == current_time:
            return after(current_time, timedelta(hours=SPACE_HEATING_DEMAND_DROP_HOURS))

        # Without a price window, the meaningful recommendation is the
        # moment heating becomes necessary (the deadline)
        if candidate is None:
            candidate = deadline

        # Ranked by instant (`key=datetime.timestamp`), not by the wall clock, which on the night
        # the clocks go back puts 02:15 CET before 02:45 CEST.
        # Wait for the cheap window, but never start before the hard
        # constraint allows...
        next_opportunity = max(
            earliest_allowed, candidate or earliest_allowed, key=datetime.timestamp
        )
        # ...and never later than the deadline (which itself cannot beat
        # the hard constraint)
        if deadline is not None:
            next_opportunity = min(
                next_opportunity,
                max(earliest_allowed, deadline, key=datetime.timestamp),
                key=datetime.timestamp,
            )

        _LOGGER.debug(
            "Next DHW opportunity for %s: %s (allowed from %s, window %s, deadline %s)",
            blocking_reason,
            next_opportunity.strftime("%Y-%m-%d %H:%M"),
            earliest_allowed.strftime("%H:%M"),
            candidate.strftime("%H:%M") if candidate else "-",
            deadline.strftime("%H:%M") if deadline else "-",
        )
        return next_opportunity

    def _find_next_non_peak_window(
        self,
        current_time: datetime,
        price_periods: list | None,
    ) -> datetime | None:
        """Find the next time period that is NOT peak pricing.

        Used to defer DHW heating during PEAK prices to the next non-peak window.

        Args:
            current_time: Current datetime
            price_periods: List of QuarterPeriod with price data

        Returns:
            Start time of next non-peak period, or fallback time if no data
        """
        if not price_periods or not self.price_analyzer:
            # No price data - try again in 1 hour (conservative fallback)
            return after(current_time, timedelta(hours=1))

        # Search through upcoming periods for the first non-peak
        for period in price_periods:
            if seconds_between(current_time, period.start_time) <= 0:
                continue

            classification = self.price_analyzer.get_classification_for_period(period)

            if classification != QuarterClassification.PEAK:
                _LOGGER.debug(
                    "Next non-peak window at %s (classification: %s)",
                    period.start_time.strftime("%H:%M"),
                    classification.value,
                )
                return period.start_time

        # No non-peak period found in forecast - try again in 2 hours
        _LOGGER.warning("No non-peak period found in price forecast - will retry in 2 hours")
        return after(current_time, timedelta(hours=2))

    def _predict_dm_at_time(
        self,
        target_time: datetime,
        current_time: datetime,
        current_dm: float,
        outdoor_temp: float,
        weather_forecast: list | None,
    ) -> float:
        """Predict what DM (thermal debt) will be at a future time.

        Uses weather forecast to estimate DM trajectory based on outdoor temperatures
        and heating system recovery rates.

        Args:
            target_time: Future datetime to predict DM for
            current_time: Current datetime
            current_dm: Current degree minutes value
            outdoor_temp: Current outdoor temperature
            weather_forecast: List of WeatherForecastHour with temperature predictions

        Returns:
            Predicted DM value at target_time
        """
        hours_ahead = seconds_between(current_time, target_time) / 3600

        if hours_ahead <= 0:
            return current_dm

        # Get outdoor temp at target time from forecast, or use current
        predicted_outdoor_temp = outdoor_temp
        if weather_forecast:
            for forecast_hour in weather_forecast:
                if hasattr(forecast_hour, "datetime") and hasattr(forecast_hour, "temperature"):
                    if seconds_between(target_time, forecast_hour.datetime) >= 0:
                        predicted_outdoor_temp = forecast_hour.temperature
                        break

        # DM recovery rate depends on outdoor temp (from thermal_layer.py constants)
        # Mild (>5°C): +40 DM/hour toward 0
        # Cold (0-5°C): +30 DM/hour toward 0
        # Very cold (<0°C): +20 DM/hour toward 0 (or negative if heating can't keep up)
        if predicted_outdoor_temp > 5:
            recovery_rate = 40.0  # DM per hour toward 0
        elif predicted_outdoor_temp > 0:
            recovery_rate = 30.0
        else:
            # Very cold: system may struggle, use lower recovery or even decline
            # If outdoor is very cold and current DM is already negative,
            # assume DM will stay negative or get worse
            recovery_rate = 20.0
            if current_dm < -500 and predicted_outdoor_temp < -5:
                # Severe cold - DM likely to worsen
                recovery_rate = -10.0  # DM getting worse

        # Simple linear prediction toward 0 (or away if very cold)
        if recovery_rate > 0:
            # Recovery toward 0
            if current_dm < 0:
                predicted_dm = min(0, current_dm + (recovery_rate * hours_ahead))
            else:
                predicted_dm = max(0, current_dm - (recovery_rate * hours_ahead))
        else:
            # DM getting worse (very cold weather)
            predicted_dm = current_dm + (recovery_rate * hours_ahead)

        return predicted_dm

    def _should_preheat_to_avoid_peak(
        self,
        current_time: datetime,
        current_dhw_temp: float,
        current_dm: float,
        outdoor_temp: float,
        price_periods: list | None,
        weather_forecast: list | None,
        dm_block_threshold: float,
    ) -> tuple[bool, str]:
        """Check if we should pre-heat DHW now to avoid being forced into PEAK later.

        Looks ahead at price forecast to identify PEAK periods, then estimates whether
        DHW would be blocked by thermal debt during hours preceding those peaks.
        If so, recommends pre-heating NOW during cheaper prices.

        Args:
            current_time: Current datetime
            current_dhw_temp: Current DHW temperature
            current_dm: Current degree minutes value
            outdoor_temp: Current outdoor temperature
            price_periods: Price forecast periods
            weather_forecast: Weather forecast for temperature predictions
            dm_block_threshold: DM threshold below which DHW is blocked

        Returns:
            Tuple of (should_preheat, reason_string)
        """
        if not price_periods or not self.price_analyzer:
            return False, ""

        # Find upcoming PEAK periods in next 24 hours
        peak_periods = []
        for period in price_periods:
            starts_in = seconds_between(current_time, period.start_time)
            if starts_in <= 0:
                continue
            if starts_in > timedelta(hours=24).total_seconds():
                break

            classification = self.price_analyzer.get_classification_for_period(period)

            if classification == QuarterClassification.PEAK:
                peak_periods.append(period)

        if not peak_periods:
            return False, ""

        # Check each PEAK period
        for peak in peak_periods:
            hours_until_peak = seconds_between(current_time, peak.start_time) / 3600

            # Estimate: will DHW be blocked by thermal debt 2 hours before this peak?
            check_time = after(peak.start_time, -timedelta(hours=2))
            if seconds_between(current_time, check_time) <= 0:
                check_time = after(current_time, timedelta(minutes=30))

            predicted_dm = self._predict_dm_at_time(
                target_time=check_time,
                current_time=current_time,
                current_dm=current_dm,
                outdoor_temp=outdoor_temp,
                weather_forecast=weather_forecast,
            )

            # Will DHW be cold by then?
            predicted_dhw_temp = current_dhw_temp - (hours_until_peak * DHW_COOLING_RATE)

            dm_will_block = predicted_dm < dm_block_threshold
            dhw_will_need_heating = predicted_dhw_temp < DHW_SAFETY_MIN

            if dm_will_block and dhw_will_need_heating:
                _LOGGER.info(
                    "PEAK avoidance: Pre-heating recommended. PEAK at %s (%.1fh away), "
                    "predicted DM=%.0f (threshold=%.0f), predicted DHW=%.1f°C",
                    peak.start_time.strftime("%H:%M"),
                    hours_until_peak,
                    predicted_dm,
                    dm_block_threshold,
                    predicted_dhw_temp,
                )
                return True, f"PEAK_AVOIDANCE_PREHEAT_{hours_until_peak:.0f}H"

        return False, ""

    def format_planning_summary(
        self,
        recommendation: str,
        current_temp: float,
        target_temp: float,
        thermal_debt: float,
        dm_thresholds: dict,
        space_heating_demand: float,
        price_classification: str,
        weather_opportunity: str | None,
    ) -> str:
        """Format human-readable DHW planning summary.

        Moved from coordinator._format_dhw_planning_summary for shared reuse.

        Args:
            recommendation: Base recommendation text
            current_temp: Current DHW temperature
            target_temp: Target DHW temperature
            thermal_debt: Current thermal debt (DM)
            dm_thresholds: Thermal debt thresholds (block, abort)
            space_heating_demand: Current heating demand in kW
            price_classification: Current price classification
            weather_opportunity: Weather opportunity text if any

        Returns:
            Multi-line human-readable summary
        """
        lines = []
        lines.append("DHW Planning Summary")
        lines.append("=" * 40)
        lines.append(f"Current: {current_temp:.1f}°C -> Target: {target_temp:.0f}°C")
        lines.append(f"Price: {price_classification}")

        # Thermal debt status
        if thermal_debt < dm_thresholds.get("abort", DM_DHW_ABORT_FALLBACK):
            status_text = f"CRITICAL (DM {thermal_debt:.0f})"
        elif thermal_debt < dm_thresholds.get("block", DM_DHW_BLOCK_FALLBACK):
            status_text = f"WARNING (DM {thermal_debt:.0f})"
        else:
            status_text = f"OK (DM {thermal_debt:.0f})"
        lines.append(f"Thermal Debt: {status_text}")

        # Space heating status
        if space_heating_demand > SPACE_HEATING_DEMAND_HIGH_THRESHOLD:
            lines.append(f"Heating Demand: HIGH ({space_heating_demand:.1f} kW)")
        elif space_heating_demand > SPACE_HEATING_DEMAND_MODERATE_THRESHOLD:
            lines.append(f"Heating Demand: MODERATE ({space_heating_demand:.1f} kW)")
        elif space_heating_demand > SPACE_HEATING_DEMAND_LOW_THRESHOLD:
            lines.append(f"Heating Demand: LOW ({space_heating_demand:.1f} kW)")
        else:
            lines.append(f"Heating Demand: MINIMAL ({space_heating_demand:.1f} kW)")

        # Weather opportunity
        if weather_opportunity:
            lines.append(f"Weather: {weather_opportunity}")

        lines.append("")
        lines.append(f"Recommendation: {recommendation}")

        return "\n".join(lines)

    def hot_water_unsafe_reason(self, thermal_debt_dm: float, indoor_temp: float) -> str | None:
        """Why hot water the owner asked for must not run, or None if it may.

        A scheduled window and a boost_dhw boost outrank thermal debt, space-heating demand and
        price (deliberate priority), but not the two points at which the house is in trouble:

          * indoor below the safety floor - the safety layer already commands maximum heat, which DHW
            would take the compressor away from;
          * degree minutes at the absolute limit - the immersion heater is engaging.

        The scheduled path's ABORT conditions are built from these same two tests
        (scheduled_dhw_abort_conditions), and the coordinator refuses and stops a boost_dhw boost on
        this predicate itself: if a cycle can start in a state its own stop rejects, it
        starts/aborts/rate-limits/restarts, cycling the compressor and heating no water. One
        predicate, both ends.
        """
        if indoor_temp < self.min_temp_limit:
            return (
                f"indoor {indoor_temp:.1f}°C is below the {self.min_temp_limit:.1f}°C safety floor - "
                f"the house needs the compressor more than the tank does"
            )

        if thermal_debt_dm <= DM_THRESHOLD_IMMERSION_LIMIT:
            return (
                f"DM {thermal_debt_dm:.0f} is at the absolute limit "
                f"{DM_THRESHOLD_IMMERSION_LIMIT:.0f} - the immersion heater is engaging and DHW "
                "must not compete with recovery"
            )

        return None

    def scheduled_dhw_abort_conditions(self) -> list[str]:
        """The abort conditions for a scheduled cycle: the safety gate, and nothing else.

        Built from the same two thresholds as `hot_water_unsafe_reason`, so a cycle that was
        permitted to start cannot be aborted by the state it started in.
        """
        return [
            f"thermal_debt < {DM_THRESHOLD_IMMERSION_LIMIT:.0f}",
            f"indoor_temp < {self.min_temp_limit:.1f}",
        ]

    def get_dm_block_and_abort_thresholds(self, outdoor_temp: float) -> tuple[float, float]:
        """Return (block, abort) degree-minute thresholds for hot water.

        BLOCK is "do not START a DHW cycle below this". ABORT is "STOP a running cycle below this".
        **Abort is always the deeper of the two, and it has to be:** a cycle sinks degree minutes, so
        an abort shallower than the block would abort every cycle on the next tick (start/stop/start).
        Both come from one place here, abort DERIVED from whichever block the caller enforces.

        The two paths enforce DIFFERENT blocks (shared EmergencyLayer at T2, local-detector fallback
        at `warning`) - left as-is, because changing it would move when hot water is refused, a safety
        behaviour and a separate question from this one.
        """
        if self.emergency_layer:
            # What should_block_dhw() actually enforces: "Block at T2 threshold or worse".
            warning = self.emergency_layer.get_adjusted_dm_thresholds(outdoor_temp)["warning"]
            block = warning - DM_CRITICAL_T2_MARGIN
        elif self.climate_detector:
            # What this branch actually enforces: `thermal_debt_dm <= warning`.
            block = self.climate_detector.get_expected_dm_range(outdoor_temp)["warning"]
        else:
            return DM_DHW_BLOCK_FALLBACK, DM_DHW_ABORT_FALLBACK

        # A running cycle gives up a buffer deeper than the block, floored at the absolute limit
        # ITSELF (not limit + buffer, which would re-create the inversion: in the coldest zone the
        # block already sits near -1400, so clamping abort up to -1340 would put it shallower than
        # block again). Deep zones have less room between block and floor, which is fine.
        abort = max(block - DM_DHW_ABORT_BUFFER, DM_THRESHOLD_IMMERSION_LIMIT)

        return block, abort

    def check_abort_conditions(
        self,
        abort_conditions: list[str],
        thermal_debt: float,
        indoor_temp: float,
        target_indoor: float,
        current_dhw_temp: float | None = None,
        safety_only: bool = False,
    ) -> tuple[bool, str | None]:
        """Check if any DHW abort conditions are triggered.

        Abort conditions are returned by DHW optimizer to monitor during active heating.
        If triggered, we should stop DHW heating early to prioritize space heating.

        EVERY CONDITION THE DECISION EMITS MUST BE HANDLED HERE. `dhw_temp >= TARGET` was
        emitted by four call sites in should_start_dhw and matched no branch below, so it
        fell through and returned "no abort" - the tank's own target, advertised as an abort
        condition, did nothing. An unrecognised condition now logs an ERROR rather than
        being skipped silently, so the next one added cannot go the same way.

        The conditions are strings because they are also displayed to the user, and parsing
        a string we formatted ourselves is the weak part of that. The guard below is what
        makes the weakness visible instead of silent.

        Args:
            abort_conditions: List of condition strings from DHW decision
                Examples: ["thermal_debt < -500", "indoor_temp < 21.5", "dhw_temp >= 50"]
            thermal_debt: Current degree minutes (DM) value
            indoor_temp: Current indoor temperature
            target_indoor: Target indoor temperature (currently unused but kept for future)
            current_dhw_temp: Current DHW temperature (BT7/BT6). None means the sensor is
                unavailable, in which case a dhw_temp condition cannot be evaluated and is
                reported as unevaluable rather than treated as not-triggered.
            safety_only: Only the thermal-debt and indoor conditions - a boost inside its
                DHW_MIN_RUN_MINUTES, which the tank reaching its target does not end.

        Returns:
            Tuple of (should_abort, reason_str)
            - should_abort: True if any condition triggered
            - reason_str: Human-readable abort reason or None
        """
        if not abort_conditions:
            return False, None

        for condition in abort_conditions:
            # Parse and evaluate "thermal_debt < THRESHOLD" condition
            if "thermal_debt <" in condition:
                try:
                    threshold = float(condition.split("<")[1].strip())
                    if thermal_debt < threshold:
                        return True, f"Thermal debt {thermal_debt:.0f} < {threshold:.0f}"
                except (ValueError, IndexError) as err:
                    _LOGGER.warning("Failed to parse abort condition '%s': %s", condition, err)
                    continue

            # Parse and evaluate "indoor_temp < THRESHOLD" condition
            elif "indoor_temp <" in condition:
                try:
                    threshold = float(condition.split("<")[1].strip())
                    if indoor_temp < threshold:
                        return True, f"Indoor {indoor_temp:.1f}°C < {threshold:.1f}°C"
                except (ValueError, IndexError) as err:
                    _LOGGER.warning("Failed to parse abort condition '%s': %s", condition, err)
                    continue

            # Parse and evaluate "dhw_temp >= TARGET": the tank reached what we asked for,
            # so stop rather than let the pump carry on past it on our open lux window.
            elif "dhw_temp >=" in condition:
                if safety_only:
                    continue
                try:
                    threshold = float(condition.split(">=")[1].strip())
                except (ValueError, IndexError) as err:
                    _LOGGER.warning("Failed to parse abort condition '%s': %s", condition, err)
                    continue
                if current_dhw_temp is None:
                    _LOGGER.debug(
                        "Cannot evaluate '%s': no DHW temperature available this cycle",
                        condition,
                    )
                    continue
                if current_dhw_temp >= threshold:
                    return True, f"DHW {current_dhw_temp:.1f}°C >= target {threshold:.1f}°C"

            else:
                _LOGGER.error(
                    "Unhandled DHW abort condition '%s' - it was emitted by the decision and "
                    "is being ignored. Add a branch for it in check_abort_conditions.",
                    condition,
                )

        return False, None

    def calculate_recommendation(
        self,
        current_dhw_temp: float,
        thermal_debt: float,
        space_heating_demand: float,
        outdoor_temp: float,
        indoor_temp: float,
        target_indoor: float,
        price_classification: str,
        current_time: datetime,
        price_periods: list | None,
        thermal_trend_rate: float = 0.0,
        climate_zone_name: str | None = None,
        weather_current_temp: float | None = None,
        price_data=None,  # PriceData for volatility calculation
        dhw_amount_minutes: float | None = None,  # Hot water amount for scheduled check
        weather_forecast: list | None = None,  # WeatherForecastHour list for predictive heating
        record: bool = True,  # False for a read-only refresh, which reports nothing
        cycle: int | None = None,  # the coordinator's control cycle; else each recorded call is one
    ) -> DHWRecommendation:
        """Calculate complete DHW heating recommendation.

        Pure logic moved from coordinator._calculate_dhw_recommendation.
        Takes all data as parameters (no HA dependencies), returns structured result.

        The coordinator should:
        1. Gather all HA-specific data (entry.data, notifications, history)
        2. Call this method with gathered data
        3. Handle HA-specific side effects (notifications)

        Args:
            current_dhw_temp: Current DHW temperature (°C)
            thermal_debt: Current degree minutes (DM)
            space_heating_demand: Current heating power (kW)
            outdoor_temp: Current outdoor temperature (°C)
            indoor_temp: Current indoor temperature (°C)
            target_indoor: Target indoor temperature (°C)
            price_classification: Price classification (very_cheap/cheap/normal/expensive/peak)
            current_time: Current datetime
            price_periods: Price period list for window scheduling
            thermal_trend_rate: Indoor temp change rate (°C/hour)
            climate_zone_name: Climate zone name for display
            weather_current_temp: Current weather temp for opportunity detection
            price_data: PriceData for volatility calculation (uses shared helper)
            dhw_amount_minutes: Hot water amount (minutes) for scheduled check (RULE 0)

        Returns:
            DHWRecommendation with recommendation, summary, details, and decision
        """
        if record:
            self._cycle = self._cycle + 1 if cycle is None else cycle
        # Calculate volatility using shared helper (consistent with space heating)
        is_volatile = False
        if self.price_analyzer and price_data:
            is_volatile = get_volatile_info(self.price_analyzer, price_data).is_volatile
            if is_volatile:
                _LOGGER.debug("DHW price volatility detected")

        indoor_deficit = max(0.0, target_indoor - indoor_temp)

        # Get DM thresholds from climate detector or use fallback
        if self.climate_detector:
            dm_range = self.climate_detector.get_expected_dm_range(outdoor_temp)
            dm_thresholds = {
                "block": dm_range["warning"],
                "abort": dm_range["critical"],
            }
            zone_name = climate_zone_name or self.climate_detector.zone_info.name
        else:
            dm_thresholds = {
                "block": DM_DHW_BLOCK_FALLBACK,
                "abort": DM_DHW_ABORT_FALLBACK,
            }
            zone_name = climate_zone_name or "Unknown"

        # Block DHW if indoor cooling rapidly AND below target
        if (
            indoor_deficit > DHW_TREND_DEFICIT_THRESHOLD
            and thermal_trend_rate < DHW_TREND_RATE_THRESHOLD
        ):
            planning_summary = (
                f"⚠️ DHW Blocked - Space Heating Priority\n"
                f"Indoor: {indoor_temp:.1f}°C (target {target_indoor:.1f}°C)\n"
                f"Trend: Cooling {abs(thermal_trend_rate):.2f}°C/hour\n"
                f"Reason: Prevent further indoor temperature drop"
            )

            recommendation = (
                f"Block DHW - Indoor temp falling rapidly ({thermal_trend_rate:.2f}°C/h), "
                f"{indoor_deficit:.1f}°C below target. Prioritize space heating."
            )

            # A decision, not None: the coordinator applies control only on a decision, so with
            # none a running boost was neither abort-checked nor stopped for as long as the room
            # cooled - which a hot-water run in the cold helps cause. The block that refuses a start
            # here now stops a running boost too.
            next_opportunity = self._find_next_dhw_opportunity(
                current_time=current_time,
                current_dhw_temp=current_dhw_temp,
                thermal_debt_dm=thermal_debt,
                outdoor_temp=outdoor_temp,
                price_periods=price_periods,
                blocking_reason="INDOOR_COOLING_RAPIDLY",
                dm_block_threshold=self.get_dm_block_and_abort_thresholds(outdoor_temp)[0],
            )
            return DHWRecommendation(
                recommendation=recommendation,
                summary=planning_summary,
                details={
                    "should_heat": False,
                    "priority_reason": "INDOOR_COOLING_RAPIDLY",
                    "current_temperature": current_dhw_temp,
                    "target_temperature": DEFAULT_DHW_TARGET_TEMP,
                    "indoor_temp": indoor_temp,
                    "indoor_trend": thermal_trend_rate,
                    "indoor_deficit": indoor_deficit,
                    "recommended_start_time": next_opportunity,
                },
                decision=DHWScheduleDecision(
                    should_heat=False,
                    priority_reason="INDOOR_COOLING_RAPIDLY",
                    target_temp=self.user_target_temp,
                    max_runtime_minutes=0,
                    abort_conditions=[],
                    recommended_start_time=next_opportunity,
                    for_safety=True,
                ),
            )

        # Get decision from should_start_dhw
        decision = self.should_start_dhw(
            current_dhw_temp=current_dhw_temp,
            space_heating_demand_kw=space_heating_demand,
            thermal_debt_dm=thermal_debt,
            indoor_temp=indoor_temp,
            target_indoor_temp=target_indoor,
            outdoor_temp=outdoor_temp,
            price_classification=price_classification,
            current_time=current_time,
            price_periods=price_periods,
            is_volatile=is_volatile,
            dhw_amount_minutes=dhw_amount_minutes,
            weather_forecast=weather_forecast,
            record=record,
            cycle=self._cycle,
        )

        if decision.priority_reason == "CRITICAL_THERMAL_DEBT":
            if self._thermal_debt_hold.seen(self._cycle, record):
                _LOGGER.warning(
                    "Hot water held back for thermal debt: DM %.0f at or below %.0f (zone %s, "
                    "outdoor %.1f°C)",
                    thermal_debt,
                    self.get_dm_block_and_abort_thresholds(outdoor_temp)[0],
                    zone_name,
                    outdoor_temp,
                )
        elif self._thermal_debt_hold.gone(self._cycle, record):
            _LOGGER.info("Hot water no longer held back for thermal debt (DM %.0f)", thermal_debt)

        # A scheduled window refused for safety, or deferred for a PEAK price, is reported in
        # should_start_dhw when it begins, and here when it ends.
        if decision.priority_reason != "DHW_SCHEDULED_BLOCKED_BY_SAFETY" and (
            self._safety_refusal.gone(self._cycle, record)
        ):
            _LOGGER.info(
                "Scheduled DHW no longer refused for safety (DM %.0f, indoor %.1f°C)",
                thermal_debt,
                indoor_temp,
            )
        if decision.priority_reason != "DHW_PEAK_AVOIDED_SCHEDULED" and (
            self._peak_deferral.gone(self._cycle, record)
        ):
            _LOGGER.info(
                "DHW scheduled deadline no longer deferred for PEAK price (temp %.1f°C)",
                current_dhw_temp,
            )

        # Get scheduled target for amount tracking
        upcoming_demand = self._check_upcoming_demand_period(current_time, current_dhw_temp)
        scheduled_min_amount = upcoming_demand["min_amount_minutes"] if upcoming_demand else None
        within_scheduled_window = (
            upcoming_demand["within_scheduled_window"] if upcoming_demand else False
        )
        hours_until_target = upcoming_demand["hours_until"] if upcoming_demand else None
        availability_time = upcoming_demand["availability_time"] if upcoming_demand else None

        # Build detailed planning attributes
        planning_details = {
            "should_heat": decision.should_heat,
            "priority_reason": decision.priority_reason,
            "current_temperature": current_dhw_temp,
            "target_temperature": decision.target_temp,
            "thermal_debt": thermal_debt,
            "thermal_debt_threshold_block": dm_thresholds["block"],
            "thermal_debt_threshold_abort": dm_thresholds["abort"],
            "thermal_debt_status": get_thermal_debt_status(thermal_debt, dm_thresholds),
            "space_heating_demand_kw": round(space_heating_demand, 2),
            "current_price_classification": price_classification,
            "outdoor_temperature": outdoor_temp,
            "indoor_temperature": indoor_temp,
            "climate_zone": zone_name,
            "recommended_start_time": decision.recommended_start_time,
            # DHW amount tracking (RULE 0) - for sensor display
            "dhw_amount_current": dhw_amount_minutes,
            "dhw_amount_target": scheduled_min_amount,
            "dhw_has_upcoming_demand": upcoming_demand is not None,
            "dhw_within_scheduled_window": within_scheduled_window,
            "dhw_hours_until_target": hours_until_target,
            "dhw_availability_time": availability_time,
            "dhw_scheduled_window_hours": DHW_SCHEDULED_WINDOW_HOURS,
        }

        # Check for weather opportunity
        weather_opportunity = None
        if weather_current_temp is not None and self.climate_detector:
            zone_avg = self.climate_detector.zone_info.winter_avg_low
            temp_deviation = outdoor_temp - zone_avg
            if temp_deviation > 5.0:
                weather_opportunity = (
                    f"Unusually warm (+{temp_deviation:.1f}°C), good for DHW heating"
                )
                planning_details["weather_opportunity"] = weather_opportunity

        # Convert decision to human-readable recommendation
        if not decision.should_heat:
            if decision.priority_reason == "CRITICAL_THERMAL_DEBT":
                recommendation = (
                    f"Block DHW - Thermal debt warning (DM: {thermal_debt:.0f}, zone: {zone_name})"
                )
            elif decision.priority_reason == "SPACE_HEATING_EMERGENCY":
                recommendation = f"Block DHW - House too cold ({indoor_temp:.1f}°C)"
            elif decision.priority_reason == "HIGH_SPACE_HEATING_DEMAND":
                recommendation = f"Delay DHW - High heating demand ({space_heating_demand:.1f} kW)"
            elif decision.priority_reason == "DHW_ADEQUATE":
                recommendation = f"DHW OK - Temperature adequate ({current_dhw_temp:.1f}°C)"
            elif decision.priority_reason == "DHW_COMFORT_WAITING_CHEAP":
                recommendation = (
                    f"Wait - Tank {current_dhw_temp:.1f}°C, heating at the next cheap price"
                )
            else:
                recommendation = "Wait - Conditions not optimal"
        else:
            # Should heat - give specific recommendation
            if decision.priority_reason == "DHW_SAFETY_MINIMUM":
                recommendation = (
                    f"Heat now - Safety minimum ({current_dhw_temp:.1f}°C < {DHW_SAFETY_MIN}°C)"
                )
            elif decision.priority_reason == "CHEAP_ELECTRICITY_OPPORTUNITY":
                recommendation = f"Heat now - Cheap electricity ({price_classification})"
            elif decision.priority_reason.startswith("URGENT_DEMAND"):
                recommendation = "Heat now - Demand period approaching"
            elif decision.priority_reason.startswith("OPTIMAL_PREHEAT"):
                recommendation = f"Heat now - Pre-heating for demand ({price_classification})"
            elif decision.priority_reason == "NORMAL_DHW_HEATING":
                recommendation = f"Heat now - Temperature low ({current_dhw_temp:.1f}°C)"
            else:
                recommendation = f"Heat recommended - Target: {decision.target_temp:.0f}°C"

        # Build human-readable planning summary
        planning_summary = self.format_planning_summary(
            recommendation=recommendation,
            current_temp=current_dhw_temp,
            target_temp=decision.target_temp,
            thermal_debt=thermal_debt,
            dm_thresholds=dm_thresholds,
            space_heating_demand=space_heating_demand,
            price_classification=price_classification,
            weather_opportunity=weather_opportunity,
        )

        return DHWRecommendation(
            recommendation=recommendation,
            summary=planning_summary,
            details=planning_details,
            decision=decision,
        )

    def _check_upcoming_demand_period(
        self, current_time: datetime, current_dhw_temp: float | None = None
    ) -> DemandPeriodInfoDict | None:
        """Check if there's a configured demand period within 24h.

        Returns scheduling info including whether we're within the scheduled window.
        The scheduled window (DHW_SCHEDULED_WINDOW_HOURS) determines when we should
        actively check if target amount is reached vs just monitoring.

        Args:
            current_time: Current datetime
            current_dhw_temp: The tank's temperature, to open the window early enough to heat it

        Returns:
            Dict with scheduling info including within_scheduled_window flag, or None
        """
        # The window opens DHW_SCHEDULED_WINDOW_HOURS before the target, or as early as a tank
        # too slow to heat in that time needs. A separate pre-schedule rule outside the window
        # handled that tank, and only that one (F-143), by waiting for the cheapest hour when no
        # hour could be spared.
        window = DHW_SCHEDULED_WINDOW_HOURS
        if current_dhw_temp is not None and current_dhw_temp < self.user_target_temp:
            window = max(
                window,
                self.estimate_heating_time(current_dhw_temp, self.user_target_temp)
                + DHW_AMOUNT_HEATING_BUFFER,
            )
        closest_period = None
        closest_hours = float("inf")

        for period in self.demand_periods:
            # Calculate next availability time (a wall-clock hour - tomorrow's 06:00 is
            # tomorrow's 06:00 whatever the clocks did overnight).
            availability_time = current_time.replace(
                hour=period.availability_hour, minute=0, second=0, microsecond=0
            )

            if availability_time < current_time:
                availability_time += timedelta(days=1)

            # But the DISTANCE to it is real hours, on the absolute time line: subtracting
            # aware local datetimes directly is wall-clock arithmetic, which loses the
            # repeated hour on the fall-back night and plans the heating an hour short.
            hours_until = (
                dt_util.as_utc(availability_time) - dt_util.as_utc(current_time)
            ).total_seconds() / 3600

            # Check if within 24h window and is closer than previous closest
            if hours_until <= DHW_SCHEDULING_WINDOW_MAX and hours_until < closest_hours:
                closest_hours = hours_until
                # Scheduling is active when within scheduled window of target time
                within_scheduled_window = hours_until <= window
                closest_period = {
                    "min_amount_minutes": period.min_amount_minutes,
                    "target_temp": period.target_temp,
                    "availability_time": availability_time,
                    "hours_until": hours_until,
                    "within_scheduled_window": within_scheduled_window,
                }

        return closest_period

    def get_recommended_dhw_schedule(
        self,
        price_data,  # Spot price data with 96 quarters
        weather_data,  # Weather forecast
        current_dhw_temp: float,
        thermal_debt_dm: float,
    ) -> list[DHWScheduleWindowDict]:
        """Calculate recommended DHW heating schedule for next 24 hours.

        Finds optimal windows based on:
        - Price (prioritize CHEAP periods)
        - Thermal debt safety
        - High demand periods
        - Weather (avoid heating before cold spells)

        Args:
            price_data: Spot price data
            weather_data: Weather forecast
            current_dhw_temp: Current DHW temperature
            thermal_debt_dm: Current thermal debt

        Returns:
            List of recommended heating windows with start/end times
        """
        # TODO: Implement smart scheduling
        # This will analyze next 24 hours and return optimal windows
        # For now, return empty list (manual control only)
        return []
