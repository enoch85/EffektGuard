"""Data update coordinator for EffektGuard."""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta
from functools import partial, wraps
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from homeassistant.components.persistent_notification import async_create
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_ON, STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.event import (
    async_call_later,
    async_track_point_in_time,
    async_track_state_change_event,
)
from homeassistant.helpers.storage import Store
from homeassistant.helpers.issue_registry import (
    IssueSeverity,
    async_create_issue,
    async_delete_issue,
)
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .adapters.nibe_adapter import hot_water_boost_call, hot_water_boost_is_on
from .const import (
    DHW_CONTROL_ISSUE_ID,
    PRICE_SOURCE_ISSUE_ID,
    AIRFLOW_DEFAULT_ENHANCED,
    AIRFLOW_DEFAULT_STANDARD,
    CONF_AIRFLOW_ENHANCED_RATE,
    CONF_AIRFLOW_STANDARD_RATE,
    CONF_AWAY,
    CONF_DHW_MIN_AMOUNT,
    CONF_ENABLE_AIRFLOW_OPTIMIZATION,
    CONF_ENABLE_OPTIMIZATION,
    CONF_HEAT_PUMP_MODEL,
    CONF_NIBE_TEMP_LUX_ENTITY,
    CONF_TARGET_INDOOR_TEMP,
    AWAY_SETBACK,
    DEFAULT_DHW_EVENING_HOUR,
    DEFAULT_DHW_MORNING_HOUR,
    DEFAULT_DHW_TARGET_TEMP,
    DEFAULT_HEAT_PUMP_MODEL,
    DEFAULT_INDOOR_TEMP,
    DHW_CONTROL_MIN_INTERVAL_MINUTES,
    DHW_MIN_AMOUNT_DEFAULT,
    DHW_MIN_RUN_MINUTES,
    DHW_READY_THRESHOLD,
    DHW_SAFETY_MIN,
    DHW_WEATHER_COOLDOWN_MINUTES,
    DM_THRESHOLD_START,
    DOMAIN,
    HEAT_PUMP_READ_RETRY_SECONDS,
    MAX_BILLING_OBSERVATION_GAP_MINUTES,
    PEAK_CONTROL_POWER_SOURCES,
    LEARNING_OBSERVATION_INTERVAL_MINUTES,
    MIN_DHW_TARGET_TEMP,
    NIBE_VENTILATION_MIN_ENHANCED_DURATION,
    NIBE_VENTILATION_MIN_REST_DURATION,
    POWER_SOURCE_ESTIMATE,
    POWER_SOURCE_EXTERNAL_METER,
    POWER_SOURCE_NIBE_CURRENTS,
    POWER_SOURCE_NONE,
    STORAGE_KEY_LEARNING,
    LEARNING_STORAGE_VERSION,
    TOLERANCE_RANGE_MULTIPLIER,
    STARTUP_GRACE_MIN_INTERVAL,
    STARTUP_MAX_GRACE_ATTEMPTS,
    STARTUP_GRACE_UPDATES,
    UPDATE_INTERVAL_MINUTES,
)
from .models.nibe import NibeF750Profile
from .models.registry import HeatPumpModelRegistry
from .optimization.adaptive_learning import AdaptiveThermalModel
from .optimization.airflow_optimizer import AirflowOptimizer
from .optimization.billing_period import BillingPeriodAccumulator
from .optimization.decision_engine import (
    OptimizationDecision,
    get_safe_default_decision,
)
from .optimization.dhw_optimizer import (
    DHWDemandPeriod,
    DHWRecommendation,
    IntelligentDHWScheduler,
)
from .optimization.effect_layer import in_billing_month
from .optimization.prediction_layer import ThermalStatePredictor
from .optimization.savings_calculator import SavingsCalculator, SavingsEstimate
from .optimization.weather_learning import WeatherPatternLearner
from .utils.compressor_monitor import CompressorHealthMonitor, CompressorSaturation
from .utils.episode import Episode
from .utils.power import power_kw_from_state
from .utils.time_utils import control_cycle, get_current_billing_period, seconds_between
from .utils.volatile_helpers import OffsetVolatilityTracker, gate_offset

if TYPE_CHECKING:
    from .models.types import EffektGuardConfigDict

_LOGGER = logging.getLogger(__name__)


def held_target_of(config: Mapping[str, Any]) -> float:
    """The indoor temperature to hold: the configured target, AWAY_SETBACK lower while AWAY."""
    target = float(config.get(CONF_TARGET_INDOOR_TEMP, DEFAULT_INDOOR_TEMP))
    return target - AWAY_SETBACK if config.get(CONF_AWAY) else target


class HeatPumpUnreadable(UpdateFailed):
    """The heat pump's required readings could not be read, after it has answered once."""


def _one_at_a_time(save):
    """Run a save of the learning data only when no other one of this coordinator is running.

    Two of the saves read the stored data back, change their own part and write all of it. A save
    made while one of them was reading - the one at Home Assistant's stop waits for no cycle - was
    overwritten with what it had read, and the other stored sections went back to how they stood.
    """

    @wraps(save)
    async def one_at_a_time(self, *args, **kwargs):
        async with self._learning_store_lock:
            return await save(self, *args, **kwargs)

    return one_at_a_time


class EffektGuardCoordinator(DataUpdateCoordinator):
    """Coordinate data updates for EffektGuard.

    This coordinator orchestrates:
    - Data collection from NIBE, spot price, and weather
    - Optimization decision calculation
    - State management and persistence
    - Updates to all entities

    Follows Home Assistant's DataUpdateCoordinator pattern for efficient
    data sharing across multiple entities.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        nibe_adapter,
        gespot_adapter,
        weather_adapter,
        decision_engine,
        effect_manager,
        entry: ConfigEntry,
    ):
        """Initialize coordinator with dependency injection."""
        super().__init__(
            hass,
            _LOGGER,
            # Hand HA the entry. Without it HA falls back to a deprecated ContextVar
            # (breaks_in_ha_version 2026.8), which is only set inside async_setup_entry - so
            # `self.config_entry` is None for a coordinator built anywhere else (audit F-073).
            config_entry=entry,
            name=DOMAIN,
            # Disable base class automatic scheduling - we use clock-aligned scheduling instead
            # This prevents drift from startup time and ensures updates at :00:10, :05:10, etc.
            update_interval=None,
        )
        self.nibe = nibe_adapter
        self.gespot = gespot_adapter
        self.weather = weather_adapter
        self.engine = decision_engine
        self.effect = effect_manager
        self.entry = entry

        # Load heat pump model profile from the single registry
        # (models self-register via decorator in models/nibe/)
        model_key = entry.data.get(CONF_HEAT_PUMP_MODEL, DEFAULT_HEAT_PUMP_MODEL)
        try:
            self.heat_pump_model = HeatPumpModelRegistry.get_model(model_key)
        except ValueError:
            _LOGGER.warning(
                "Unknown heat pump model '%s', falling back to %s - "
                "check the heat pump model setting",
                model_key,
                DEFAULT_HEAT_PUMP_MODEL,
            )
            self.heat_pump_model = NibeF750Profile()  # type: ignore[call-arg]

        _LOGGER.info(
            "Loaded heat pump model: %s (%s)",
            self.heat_pump_model.model_name,
            self.heat_pump_model.model_type,
        )

        # Learning modules
        self.adaptive_learning = AdaptiveThermalModel()
        self.thermal_predictor = ThermalStatePredictor()
        # Pass climate zone info for seasonal-aware defaults
        climate_zone_info = decision_engine.climate_detector.zone_info
        self.weather_learner = WeatherPatternLearner(climate_zone_info=climate_zone_info)

        # Compressor health monitoring (Oct 19, 2025)
        self.compressor_monitor = CompressorHealthMonitor()
        self.compressor_stats = None  # Latest CompressorStats from monitor
        # Whether the compressor has any frequency left to give: the wear guard's trigger. Fed by the
        # paths that drive the pump (the control cycle, explicit commands), never by a read-only
        # refresh: anything may trigger one, and it is not a sample of the run.
        self.compressor_saturation = CompressorSaturation()

        # DHW temporary lux entity (stored once, reused everywhere)
        self.temp_lux_entity = entry.data.get(CONF_NIBE_TEMP_LUX_ENTITY)

        # DHW optimizer - pass climate detector for climate-aware thresholds
        # Get user-configured DHW target temperature (default 50°C)
        dhw_target_temp = float(entry.options.get("dhw_target_temp", DEFAULT_DHW_TARGET_TEMP))

        # Get user-configured minimum hot water amount (default 5 minutes)
        dhw_min_amount = int(entry.options.get(CONF_DHW_MIN_AMOUNT, DHW_MIN_AMOUNT_DEFAULT))

        # Configure DHW demand periods from options
        demand_periods = []

        # Morning demand period (e.g., shower time)
        if entry.options.get("dhw_morning_enabled", True):
            morning_hour = int(entry.options.get("dhw_morning_hour", DEFAULT_DHW_MORNING_HOUR))
            demand_periods.append(
                DHWDemandPeriod(
                    availability_hour=morning_hour,
                    target_temp=dhw_target_temp,  # User-configurable target
                    duration_hours=2,  # 2-hour window
                    min_amount_minutes=dhw_min_amount,  # User-configurable min amount
                )
            )

        # Evening demand period (e.g., dishes, evening shower)
        if entry.options.get("dhw_evening_enabled", True):
            evening_hour = int(entry.options.get("dhw_evening_hour", DEFAULT_DHW_EVENING_HOUR))
            demand_periods.append(
                DHWDemandPeriod(
                    availability_hour=evening_hour,
                    target_temp=dhw_target_temp,  # User-configurable target
                    duration_hours=3,  # 3-hour window
                    min_amount_minutes=dhw_min_amount,  # User-configurable min amount
                )
            )

        # Pass climate detector, emergency layer, and price analyzer from decision engine
        # EmergencyLayer provides consistent thermal debt blocking logic
        # PriceAnalyzer provides shared price forecast and window search
        self.dhw_optimizer = IntelligentDHWScheduler(
            demand_periods=demand_periods,
            climate_detector=decision_engine.climate_detector,
            user_target_temp=dhw_target_temp,
            emergency_layer=decision_engine.emergency_layer,
            price_analyzer=decision_engine.price,
        )
        self.dhw_optimizer.set_up_at = entry.created_at
        self._bt7_history_read = False  # the recorder's BT7 history, read once BT7 is bound

        # Descriptive cost comparisons (legacy storage/API names retained)
        self.savings_calculator = SavingsCalculator()

        # Airflow optimizer for exhaust air heat pumps (F750/F730)
        # Only created if model supports exhaust airflow optimization
        self.airflow_optimizer = None
        if self.heat_pump_model.supports_exhaust_airflow:
            flow_standard = float(
                entry.options.get(
                    CONF_AIRFLOW_STANDARD_RATE,
                    entry.data.get(CONF_AIRFLOW_STANDARD_RATE, AIRFLOW_DEFAULT_STANDARD),
                )
            )
            flow_enhanced = float(
                entry.options.get(
                    CONF_AIRFLOW_ENHANCED_RATE,
                    entry.data.get(CONF_AIRFLOW_ENHANCED_RATE, AIRFLOW_DEFAULT_ENHANCED),
                )
            )
            self.airflow_optimizer = AirflowOptimizer(
                flow_standard=flow_standard,
                flow_enhanced=flow_enhanced,
            )
            _LOGGER.debug(
                "Airflow optimizer initialized: standard %.0f m³/h, enhanced %.0f m³/h",
                flow_standard,
                flow_enhanced,
            )
        else:
            _LOGGER.debug(
                "Airflow optimizer not available - model %s does not support exhaust airflow",
                self.heat_pump_model.model_name,
            )

        # Track airflow enhancement state for minimum duration enforcement
        self._airflow_enhance_start: datetime | None = None
        # How long the airflow optimizer asked this enhancement to run (15-60 min, by deficit).
        # This bounds the fan's minimum run time so a marginal decision cannot cycle it every tick.
        self._airflow_enhance_minutes: int = NIBE_VENTILATION_MIN_ENHANCED_DURATION
        # When the fan last returned to normal, so it cannot be re-enhanced on the very next tick.
        self._airflow_normal_since: datetime | None = None
        # The optimizer is off and the fan has been seen at normal: a boost is the household's own
        self._fan_left_alone = False
        # The boost that runs is EffektGuard's own: the switch has not left "on" since it started it
        self._own_fan_boost = False
        self._fan_listener = None  # Unsubscribes the watch on the fan switch - see _watch_the_fan

        if demand_periods:
            try:
                # Format DHW periods for logging (handle both real values and test mocks)
                formatted_periods = []
                for p in demand_periods:
                    try:
                        hour = int(p.availability_hour)
                        temp = float(p.target_temp)
                        formatted_periods.append(f"{hour:02d}:00 ({temp:.1f}°C)")
                    except (TypeError, ValueError):
                        # Fallback for mock objects in tests
                        formatted_periods.append(f"{p.availability_hour}:00 ({p.target_temp}°C)")

                _LOGGER.info("DHW demand periods configured: %s", formatted_periods)

                # Debug logging for type validation
                _LOGGER.debug(
                    "DHW periods configured: %s (types: %s)",
                    [f"{p.availability_hour}:00" for p in demand_periods],
                    [f"{type(p.availability_hour).__name__}" for p in demand_periods],
                )
            except (AttributeError, TypeError, ValueError) as err:
                _LOGGER.debug("Could not format DHW periods: %s", err)

        # Learning storage
        self.learning_store = Store(hass, LEARNING_STORAGE_VERSION, STORAGE_KEY_LEARNING)
        self._learning_store_lock = asyncio.Lock()

        # State tracking
        self.current_offset: float = 0.0
        self.last_applied_offset: float | None = None  # Last offset written to NIBE
        self.last_offset_timestamp: datetime | None = None  # When offset was last applied
        # Daily high-water mark (display + diagnostics). Monotonically non-decreasing
        # until the midnight reset. NEVER pass this to the decision engine as
        # "current power" - see current_power_kw.
        self.peak_today: float = 0.0
        # Instantaneous whole-house power (kW), refreshed every cycle by
        # _update_peak_tracking. None in a cycle without a measurement - an estimate is not
        # one - and peak protection then stands down rather than acting on a guess.
        self.current_power_kw: float | None = None
        # What the effect tariff bills: the time-weighted mean power over one billing period,
        # BILLING_PERIOD_MINUTES long. That is a quarter-hour for the owner's tariff; an hourly
        # mean is Ellevio's rule, not every Swedish operator's, so the length is a constant and
        # not an assumption baked in here (F-107 tracks making it user-configurable). The
        # arithmetic lives in billing_period.py, once, so the simulator runs the same object
        # rather than a second copy.
        self._billing_period = BillingPeriodAccumulator()
        self.last_decision_time = None
        self._learned_data_changed = False  # Track if learning data needs saving
        self._last_learning_save: datetime | None = None  # Track last learned data save time
        self._last_predictor_save: datetime | None = None  # Track last thermal predictor save
        self._grace_period_ended_logged = False  # Track if grace period end was logged
        self._last_update_date = dt_util.now().date()  # Track date for daily resets
        # When the last hot-water boost started (EffektGuard's or boost_dhw's): the next starts
        # DHW_CONTROL_MIN_INTERVAL_MINUTES later at the earliest. A stop does not move it.
        self._last_dhw_control_time: datetime | None = None
        self._last_weather_record_date = dt_util.now().date()  # Track weather recording date
        self._predictor_save_interval = timedelta(
            minutes=UPDATE_INTERVAL_MINUTES
        )  # Throttle to coordinator update interval

        # Offset volatility tracking (prevents rapid back-and-forth offset changes)
        # Uses same min duration as price volatility (45 min) for consistency
        self._offset_volatility_tracker = OffsetVolatilityTracker()
        # An emergency decision going past the volatility gate is reported when it begins and when
        # it ends, not on every cycle; again when it goes past by another path.
        self._emergency_report = Episode()
        self._emergency_bypass: str | None = None
        # Control cycles that read the pump and decided, numbered for these reports (utils/episode.py)
        self._control_cycles = 0

        # Peak tracking metadata (for sensor attributes)
        self.peak_today_time: datetime | None = None  # When today's peak occurred
        self.peak_today_source: str = "unknown"  # external_meter, nibe_currents, estimate
        self.peak_today_period: int | None = None  # the billing period (0-95) for the effect tariff
        self.yesterday_peak: float = 0.0  # Yesterday's peak for comparison

        # DHW tracking (unified: is_hot_water OR temp_lux active)
        self.last_dhw_heated = None  # Last time DHW was in heating mode
        self.last_dhw_temp = None  # Last BT7 temperature for trend analysis
        self.dhw_heating_start = None  # When current/last DHW cycle started
        self.dhw_heating_end = None  # When last DHW cycle ended
        self.dhw_was_active = False  # Track DHW state (is_hot_water OR temp_lux)
        # True while a temporary-lux boost that EFFEKTGUARD started is still running. The owner may
        # also start one from the heat pump's own panel or their own automation, and that one is
        # none of our business - so neither shutdown nor the optimiser cancels a boost we did not
        # start.
        self._lux_boost_is_ours = False
        # While set, a boost_dhw SERVICE call owns the lux switch: ordinary price optimization
        # may not cancel it before this instant. Safety still may - see _apply_dhw_control.
        self._service_boost_until: datetime | None = None
        # Unsubscribes the lux switch's off watch - see setup_lux_listener
        self._lux_listener = None
        # When EffektGuard's own running boost started - it runs DHW_MIN_RUN_MINUTES at least
        self._lux_boost_started_at: datetime | None = None

        # Spot price savings tracking (per-cycle accumulation)
        self._daily_spot_savings: float = 0.0  # Accumulates during day, recorded at midnight
        self._daily_spot_comparison_observed = False

        # Startup tracking - gracefully handle missing entities during HA startup
        # MyUplink integration can take 45-50 seconds to initialize entities
        self._first_successful_update = False
        # Consecutive cycles spent waiting for the heat pump to appear. Bounded: see
        # STARTUP_MAX_GRACE_ATTEMPTS. Distinct from _startup_update_count below, which counts
        # observation cycles AFTER the pump is already answering.
        self._startup_grace_attempts = 0
        self._startup_update_count = 0  # Count updates before ending grace period
        self._startup_grace_updates = (
            STARTUP_GRACE_UPDATES  # Require N updates before active control
        )
        self._clock_aligned = False  # Wait for 5-min alignment (:00:10, :05:10, :10:10, etc.)
        self._unsub_aligned_refresh = None  # Clock-aligned refresh subscription
        self._unsub_read_retry = None  # The second try of a cycle that could not read the pump
        # Startup grace: timeout after which observation cycles begin. A deadline in UTC - on the
        # local clock a restart at 02:59 CEST on the night the clocks go back stayed locked out
        # until 03:01 CET, 62 real minutes.
        self._startup_grace_timeout = dt_util.utcnow() + timedelta(
            seconds=STARTUP_GRACE_MIN_INTERVAL
        )

        # Whether the "no price source" repair issue is currently raised.
        self._price_issue_active = False
        self._dhw_issue_active = False

        # One writer at a time. See _drive_the_pump: the aligned control loop and a service that
        # commands the pump are both long coroutines, and asyncio interleaves them freely.
        self._control_lock = asyncio.Lock()

        # Power sensor availability tracking (event-driven)
        # Event listener detects when external power sensor becomes available during startup
        # Listener unsubscribes after detection to avoid overhead
        self._power_sensor_available = False
        # A meter that has answered before and is not answering now (unavailable, unknown or
        # unreadable). Reported once when the outage begins and once when it ends, not every cycle.
        self._power_meter_silent = False
        # The last-resort estimate is reported once, until a real measurement is seen again
        self._power_fallback_reported = False
        # Learning observes hourly, not per control cycle - see _record_learning_observations
        self._last_learning_observation: datetime | None = None
        self._power_sensor_listener = None

    def _calculate_next_aligned_time(self) -> datetime:
        """Calculate next 5-minute boundary + 10 seconds.

        Aligns to 5-minute boundaries (:00:10, :05:10, :10:10, etc.)
        to ensure consistent timing relative to 15-minute spot price quarters.
        The +10 seconds gives sensors time to update before we read them.

        Computed in UTC so that consecutive ticks are five REAL minutes apart. On the local clock
        `now + timedelta` is wall-clock arithmetic: at 02:55:10 CEST on the night the clocks go
        back it scheduled 03:00:10 CET, 65 minutes away, and inside the repeated hour it scheduled
        ticks up to 55 minutes in the past, which Home Assistant fires at once. Every UTC offset is
        a multiple of 15 minutes, so the ticks still land at :XX:10 on the local clock.

        Returns:
            Next aligned datetime, in UTC
        """
        now = dt_util.utcnow()
        # Align to 5-minute boundaries (UPDATE_INTERVAL_MINUTES)
        minutes_past = now.minute % UPDATE_INTERVAL_MINUTES
        seconds_past = now.second

        if minutes_past == 0 and seconds_past < 10:
            # Within current 5-minute boundary, before :10
            seconds_to_next = 10 - seconds_past
        else:
            # Schedule for next 5-minute boundary + 10 seconds
            minutes_to_next = UPDATE_INTERVAL_MINUTES - minutes_past
            seconds_to_next = (minutes_to_next * 60) - seconds_past + 10

        return now + timedelta(seconds=seconds_to_next)

    def _schedule_aligned_refresh(self) -> None:
        """Schedule next update at aligned time (bypasses base class drift).

        Updates are aligned to :XX:10 (10 seconds past each 5-minute mark).
        This gives sensors time to update before we read them, and aligns
        with 15-minute spot price intervals.
        """
        # Never re-arm a coordinator that has been shut down. _do_aligned_refresh calls this from
        # a `finally`, so an update in flight when the entry unloads would otherwise arm a fresh
        # timer on a dead object - two coordinators driving one pump with conflicting offsets.
        if self._shutdown_requested:
            _LOGGER.debug("Coordinator shut down - not re-arming the aligned refresh")
            return

        # Cancel any existing schedule
        if self._unsub_aligned_refresh:
            self._unsub_aligned_refresh()
            self._unsub_aligned_refresh = None

        next_time = self._calculate_next_aligned_time()

        @callback
        def _on_refresh(_now: datetime) -> None:
            self.hass.async_create_task(self._do_aligned_refresh())

        self._unsub_aligned_refresh = async_track_point_in_time(self.hass, _on_refresh, next_time)

        if not self._clock_aligned:
            self._clock_aligned = True
            _LOGGER.info(
                "Clock aligned to %s (updates every 5 min at :00:10, :05:10, :10:10, etc.)",
                dt_util.as_local(next_time).strftime("%H:%M:%S"),
            )
        else:
            _LOGGER.debug("Next update at %s", dt_util.as_local(next_time).strftime("%H:%M:%S"))

    def _schedule_read_retry(self) -> None:
        """Run the control cycle once more, HEAT_PUMP_READ_RETRY_SECONDS from now.

        A timer of its own: every successful read re-arms the aligned one, a read-only refresh
        included, and sharing it would let that read cancel the retry.
        """
        if self._shutdown_requested:
            _LOGGER.debug("Coordinator shut down - not arming a read retry")
            return

        if self._unsub_read_retry:
            self._unsub_read_retry()

        @callback
        def _on_retry(_now: datetime) -> None:
            self._unsub_read_retry = None
            self.hass.async_create_task(self._do_aligned_refresh(retry=True))

        self._unsub_read_retry = async_call_later(
            self.hass, HEAT_PUMP_READ_RETRY_SECONDS, _on_retry
        )

    async def _do_aligned_refresh(self, *, retry: bool = False) -> None:
        """Perform one refresh and ALWAYS re-arm the next aligned update.

        Sole owner of the aligned timer: the base scheduler is disabled (update_interval=None), so
        nothing else re-arms it. That is why the broad `except Exception` is correct - anything the
        update path raises would otherwise kill the task silently and permanently
        (`last_update_success` stays True while the pump holds its last offset until HA restarts).
        The `finally` re-arms so the loop survives any single bad cycle.

        A failure is published as Home Assistant's own refresh publishes one: logged and handed to
        the entities on the transition, so they go unavailable instead of showing the last good
        cycle, and the recovery is logged.

        A cycle that cannot read the heat pump runs once more, HEAT_PUMP_READ_RETRY_SECONDS later,
        before that failure is shown: the pump's source is often back by then, and the cycle's work
        is done late rather than not at all. Until then the entities show the last cycle, as they
        do between any two cycles. A failure shown also ends the hot-water boosts it leaves
        unsupervised (_hot_water_without_a_reading).

        Args:
            retry: This run is that second try, so a failed read is shown.
        """
        try:
            # The one place the pump is driven on a schedule. `_drive_the_pump` holds the control
            # lock, so a service commanding the pump at the same moment waits its turn.
            data = await self._drive_the_pump(scheduled=True)
        except HeatPumpUnreadable as err:
            if retry:
                self.async_set_update_error(err)
                await self._hot_water_without_a_reading()
            else:
                _LOGGER.info(
                    "Could not read the heat pump, trying again in %d s: %s",
                    HEAT_PUMP_READ_RETRY_SECONDS,
                    err,
                )
                self._schedule_read_retry()
        except UpdateFailed as err:
            # Expected degradation: the heat pump never answered after start-up.
            self.async_set_update_error(err)
        except Exception as err:  # noqa: BLE001 - supervisory loop; see docstring
            _LOGGER.exception(
                "Unexpected error during EffektGuard update. The update loop will continue; "
                "entities are marked unavailable for this cycle and no offset was written."
            )
            self.async_set_update_error(err)
        else:
            if not self.last_update_success:
                _LOGGER.info("Reading the heat pump recovered")
            self.async_set_updated_data(data)
        finally:
            # ALWAYS re-arm. Without this the coordinator dies permanently on any
            # unhandled exception, because update_interval is None.
            self._schedule_aligned_refresh()

    async def async_initialize_learning(self) -> None:
        """Initialize learning modules by loading persisted data.

        Called once during coordinator setup to restore learned parameters
        from previous sessions.
        """
        _LOGGER.debug("Initializing learning modules...")

        try:
            learned_data = await self._load_learned_data()

            if learned_data:
                # Restore last_applied_offset - try NIBE entity first (source of truth),
                # fall back to stored value if entity not available during startup
                offset_synced = False
                offset_entity = self.nibe.entity_cache.get("offset")
                if offset_entity:
                    state = self.hass.states.get(offset_entity)
                    if state and state.state not in ["unavailable", "unknown"]:
                        try:
                            self.last_applied_offset = float(int(float(state.state)))
                            _LOGGER.info(
                                "Synced with NIBE offset: %d°C", int(self.last_applied_offset)
                            )
                            offset_synced = True
                        except (ValueError, TypeError, OverflowError):  # int() of "inf"
                            pass

                # Fall back to stored value if NIBE entity wasn't available
                if not offset_synced and "last_offset" in learned_data:
                    stored = learned_data["last_offset"].get("value")
                    if stored is not None:
                        self.last_applied_offset = float(int(stored))
                        _LOGGER.info(
                            "Restored offset from storage: %d°C (NIBE entity not yet available)",
                            int(self.last_applied_offset),
                        )

                # Restore adaptive thermal model. Not its thermal mass: setup gives the model the
                # owner's setting (_create_coordinator), which a stored value must not outrank.
                # This section and the two after it are each read on their own: one that cannot be
                # read ended the whole restore, and everything stored after it was lost with it.
                if "thermal_model" in learned_data:
                    try:
                        thermal_data = learned_data["thermal_model"]
                        self.adaptive_learning = AdaptiveThermalModel.from_dict(thermal_data)
                        if self.adaptive_learning.observations:
                            self._last_learning_observation = self.adaptive_learning.observations[
                                -1
                            ].timestamp
                        _LOGGER.info(
                            "Restored thermal model: %d hourly observations",
                            len(self.adaptive_learning.observations),
                        )
                    except (ValueError, KeyError, AttributeError, TypeError) as err:
                        _LOGGER.warning("The stored thermal model cannot be read: %s", err)

                # Restore thermal predictor (temperature trends)
                if "thermal_predictor" in learned_data:
                    try:
                        self.thermal_predictor = ThermalStatePredictor.from_dict(
                            learned_data["thermal_predictor"]
                        )
                        _LOGGER.info(
                            "Restored thermal predictor with %d historical snapshots",
                            len(self.thermal_predictor.state_history),
                        )
                    except (ValueError, KeyError, AttributeError, TypeError) as err:
                        _LOGGER.warning("The stored thermal predictor cannot be read: %s", err)

                # Restore weather patterns. Log the count load_from_dict REPORTS, not a key
                # looked up hopefully: the previous line read summary["total_weeks"], which
                # get_pattern_database_summary has never returned, so it logged the `0`
                # default on every restart - including the restarts where nothing restored
                # at all, which is what was actually happening.
                if "weather_patterns" in learned_data:
                    try:
                        restored = self.weather_learner.load_from_dict(
                            learned_data["weather_patterns"]
                        )
                        summary = self.weather_learner.get_pattern_database_summary()
                        _LOGGER.info(
                            "Restored %d weather patterns across %d calendar periods",
                            restored,
                            summary.get("periods_covered", 0),
                        )
                    except (ValueError, KeyError, AttributeError, TypeError) as err:
                        _LOGGER.warning("The stored weather patterns cannot be read: %s", err)

                # Restore DHW optimizer state (critical for Legionella safety tracking)
                if "dhw_state" in learned_data and self.dhw_optimizer:
                    dhw_state = learned_data["dhw_state"]
                    # Use the new restore method for all DHW state
                    self.dhw_optimizer.restore_from_persistence(dhw_state)

                # Restore where the pump starts its immersion heater. Saved as "heater_start"
                # before the immersion heater had one name (v0.9.0).
                saved_start = learned_data.get("immersion_start", learned_data.get("heater_start"))
                if saved_start is not None:
                    self.engine.immersion_start.restore(saved_start)

                # Restore the price-timing comparison: a restart does not start it again
                if "price_comparison" in learned_data:
                    self._restore_price_comparison(learned_data["price_comparison"])

                _LOGGER.info("Learning modules initialized successfully")
            else:
                _LOGGER.info("No learned data found - starting fresh learning")

        except (OSError, ValueError, KeyError, AttributeError) as err:
            _LOGGER.warning("Failed to initialize learning modules: %s", err)
            # Continue with fresh learning

    def setup_power_sensor_listener(self) -> None:
        """Set up event listener to detect when external power sensor becomes available.

        Uses Home Assistant's event bus to react immediately when the power sensor
        state changes from unknown/unavailable to a valid value. This provides
        instant detection during startup without polling overhead.

        The listener automatically unsubscribes after detecting availability,
        so there's no ongoing event processing overhead.
        """
        # Check if we have an external power sensor configured
        if not self.nibe.power_sensor_entity:
            _LOGGER.debug("No external power sensor configured - skipping availability listener")
            return

        power_entity_id = self.nibe.power_sensor_entity

        # Check if sensor is already available (immediate check)
        power_state = self.hass.states.get(power_entity_id)
        if power_state and power_state.state not in ["unknown", "unavailable"]:
            self._power_sensor_available = True
            _LOGGER.info("External power sensor %s already available at startup", power_entity_id)
            return

        @callback
        def power_sensor_state_changed(event):
            """Handle power sensor state change event."""
            # Filter for this specific entity ID
            if event.data.get("entity_id") != power_entity_id:
                return

            new_state = event.data.get("new_state")
            # Filter out events without new_state (deletions)
            if new_state is None:
                return

            if new_state.state not in ["unknown", "unavailable"]:
                if not self._power_sensor_available:
                    _LOGGER.info(
                        "External power sensor %s is now available (state: %s)",
                        power_entity_id,
                        new_state.state,
                    )
                    self._power_sensor_available = True

                    # Unsubscribe - we don't need this listener anymore
                    if self._power_sensor_listener:
                        self._power_sensor_listener()
                        self._power_sensor_listener = None
                        _LOGGER.debug("Power sensor availability listener unsubscribed")

                    # Trigger immediate coordinator refresh to start using the sensor
                    self.hass.async_create_task(self.async_request_refresh())

        # Subscribe to state_changed events (no event_filter parameter)
        self._power_sensor_listener = self.hass.bus.async_listen(
            "state_changed",
            power_sensor_state_changed,
        )

        _LOGGER.debug(
            "Listening for external power sensor %s availability (current state: %s)",
            power_entity_id,
            power_state.state if power_state else "None",
        )

    async def _set_temporary_lux(self, on: bool) -> bool:
        """Command the hot-water boost. The ONE place that records WHO STARTED IT.

        That record is what lets `_cancel_our_dhw_boost` tell ours from the household's; reaching
        the switch directly disowns a boost we started, leaving it to run to NIBE's lux timeout.
        Starting from a shut-down coordinator is refused; STOPPING is not - it is the cleanup, and
        runs during shutdown.

        tests/unit/test_a_hot_water_boost_we_started_is_a_hot_water_boost_we_stop.py
        """
        if not self.temp_lux_entity:
            return False

        if on and self._shutdown_requested:
            _LOGGER.debug(
                "Coordinator is shut down - refusing to start a hot-water boost. The entry is "
                "unloaded; nothing would be left to stop it."
            )
            return False

        # Home Assistant skips a missing or unavailable entity with a log line and returns, so the
        # call below would report a switch it never reached as switched.
        state = self.hass.states.get(self.temp_lux_entity)
        if state is None or state.state == STATE_UNAVAILABLE:
            _LOGGER.warning(
                "Temporary lux %s is %s - not switching it %s",
                self.temp_lux_entity,
                "missing" if state is None else "unavailable",
                "on" if on else "off",
            )
            return False

        try:
            # Whatever the entity is - a lux switch, a helper, an S-series' number - its call
            # goes through this same one door.
            await self.hass.services.async_call(
                *hot_water_boost_call(self.temp_lux_entity, on), blocking=True
            )
        except (HomeAssistantError, AttributeError, OSError, ValueError) as err:
            _LOGGER.error("Failed to set temporary lux to %s: %s", on, err)
            return False

        if on and self._shutdown_requested:
            # The entry unloaded while the call was in flight, and its cleanup found no boost of
            # ours to cancel - the record below is made only now. Stop it here, or it runs to
            # NIBE's lux timeout with nothing left to stop it.
            _LOGGER.info(
                "The entry unloaded while a hot-water boost was starting on %s - switching it off",
                self.temp_lux_entity,
            )
            await self._set_temporary_lux(False)
            return False

        # Ours if we switched it on; not ours once it is off, whoever asked for that.
        if on:
            self._lux_boost_is_ours = True
        else:
            self._lux_turned_off()
        return True

    @callback
    def _lux_turned_off(self) -> None:
        """An off reading ends every claim on the boost: EffektGuard's own and a boost_dhw window.

        The one place a claim ends. Unavailable, unknown or a missing state says nothing - the boost
        may well be running - so only an off reading comes here.
        """
        self._lux_boost_is_ours = False
        self._service_boost_until = None
        self._lux_boost_started_at = None

    def setup_lux_listener(self) -> None:
        """Watch the lux switch for off between control cycles.

        Read only at each cycle, an off and on again in between left the old claim standing, and
        the household's new boost was then switched off as EffektGuard's own - at the old window's
        end, or on the next reload.
        """
        if not self.temp_lux_entity:
            return

        @callback
        def _lux_changed(event) -> None:
            if hot_water_boost_is_on(self.temp_lux_entity, event.data["new_state"]) is False:
                self._lux_turned_off()

        self._lux_listener = async_track_state_change_event(
            self.hass, [self.temp_lux_entity], _lux_changed
        )

    async def _cancel_our_dhw_boost(self) -> None:
        """Turn off a temporary-lux boost that EffektGuard started, if one is still running.

        Called on unload, and when Home Assistant stops. A boost the OWNER started is left alone.
        """
        # Whatever happens below, the entry is going away - no service window survives it.
        self._service_boost_until = None
        if not (self._lux_boost_is_ours and self.temp_lux_entity):
            return

        state = self.hass.states.get(self.temp_lux_entity)
        if not hot_water_boost_is_on(self.temp_lux_entity, state):
            self._lux_boost_is_ours = False
            return

        _LOGGER.info(
            "Cancelling the EffektGuard hot-water boost on %s before unload - it would otherwise "
            "run to NIBE's own timeout with nothing left to stop it",
            self.temp_lux_entity,
        )
        await self._set_temporary_lux(False)

    async def _end_user_dhw_boost_when_due(self, nibe_data, now_time: datetime) -> None:
        """End a boost_dhw boost when its duration is over or the house is no longer safe for it.

        Runs on every control cycle. It used to live inside the hot-water optimiser's control, which
        runs only while hot-water optimisation is switched on (default off), the tank is read and the
        optimiser gives a decision - so in the default configuration nothing ended the boost but
        NIBE's own lux timeout, and even with it on, a decision to hold hot water back for thermal
        debt carried no abort and left the boost running at any debt.

        The stop is the predicate that refuses the start (async_start_dhw_boost) and gates the
        scheduled window: price never ends a user boost, the ordinary thermal-debt block does not
        either, the safety gate does. Without a reading (nibe_data None: the pump cannot be read)
        safety cannot be judged, as at the start, and the window still closes on time.
        """
        if self._service_boost_until is None:
            return

        state = self.hass.states.get(self.temp_lux_entity) if self.temp_lux_entity else None
        is_lux_on = hot_water_boost_is_on(self.temp_lux_entity, state)
        if is_lux_on is False:
            # NIBE's own lux timeout, or the household, ended it first.
            self._lux_turned_off()
            return
        if is_lux_on is None:
            # Missing, unavailable or unknown is not an end: the boost may well be running.
            return

        unsafe = (
            self.dhw_optimizer.hot_water_unsafe_reason(
                nibe_data.degree_minutes, nibe_data.indoor_temp
            )
            if nibe_data is not None
            else None
        )
        if unsafe is None and now_time < self._service_boost_until:
            return

        # The window closes with the switch: a stop that failed is tried again next cycle.
        if not await self._set_temporary_lux(False):
            return
        self._service_boost_until = None
        if unsafe:
            _LOGGER.warning("User DHW boost stopped for safety: %s", unsafe)
        else:
            _LOGGER.info("User DHW boost window ended - returning temporary lux to normal")

    async def _stop_our_unsupervised_boost(self, why: str) -> None:
        """Stop the optimiser's own boost when nothing supervises it any more.

        The optimiser's boost runs while the optimiser decides on it (_apply_dhw_control). With
        hot-water optimisation switched off, or the pump unreadable, nothing does, and the boost ran
        on to NIBE's own lux timeout. Inside its minimum run too: nothing then tells whether the
        house needs the compressor. A boost_dhw window is the user's, and ends by its own rule.
        """
        if self._service_boost_until is not None or not (
            self._lux_boost_is_ours and self.temp_lux_entity
        ):
            return
        state = self.hass.states.get(self.temp_lux_entity)
        is_lux_on = hot_water_boost_is_on(self.temp_lux_entity, state)
        if is_lux_on is False:
            self._lux_turned_off()
            return
        if is_lux_on is None:
            # Unavailable or unknown says nothing about the boost: the next reading decides.
            return
        _LOGGER.warning("Stopping the hot-water boost EffektGuard started: %s", why)
        await self._set_temporary_lux(False)

    async def _hot_water_without_a_reading(self) -> None:
        """The heat pump cannot be read: a boost_dhw window still closes on time, and ours stops.

        The failed cycle ends before its hot-water control, so neither ran: a user boost stayed on
        past its window and the optimiser's boost ran on to NIBE's lux timeout.
        """
        now_time = dt_util.now()
        async with self._control_lock:
            await self._end_user_dhw_boost_when_due(None, now_time)
            await self._stop_our_unsupervised_boost("the heat pump cannot be read")

    async def async_shutdown(self) -> None:
        """Clean shutdown of coordinator.

        Saves all persistent state before unload:
        - Learning module data (thermal model, weather patterns)
        - Effect tracking state (monthly peaks)

        Called during integration unload or reload, and when Home Assistant stops (it does not
        unload config entries then - see async_setup_entry).

        IDEMPOTENT BY DESIGN. This runs TWICE per unload: the base DataUpdateCoordinator
        registers `config_entry.async_on_unload(self.async_shutdown)` in its __init__, and
        async_unload_entry also calls it explicitly. Without the guard below, every unload
        saved the learning data and the effect peaks twice.
        """
        if self._shutdown_requested:
            _LOGGER.debug("Coordinator already shut down - ignoring repeat call")
            return

        _LOGGER.debug("Shutting down EffektGuard coordinator")

        # Base shutdown FIRST: it sets `_shutdown_requested` (which stops an in-flight
        # _do_aligned_refresh from re-arming its timer, making the reload's coordinator the only
        # writer) and shuts down the debouncer (a trailing debounced refresh could otherwise fire
        # after unload and write an offset).
        await super().async_shutdown()

        try:
            # Unsubscribe aligned refresh timer (if active)
            unsub = getattr(self, "_unsub_aligned_refresh", None)
            if unsub is not None:
                unsub()
                self._unsub_aligned_refresh = None
            unsub_retry = getattr(self, "_unsub_read_retry", None)
            if unsub_retry is not None:
                unsub_retry()
                self._unsub_read_retry = None

            # Unsubscribe power sensor listener if still active
            if self._power_sensor_listener:
                self._power_sensor_listener()
                self._power_sensor_listener = None
                _LOGGER.debug("Power sensor availability listener unsubscribed")
            unsub_lux = getattr(self, "_lux_listener", None)
            if unsub_lux is not None:
                unsub_lux()
                self._lux_listener = None
            unsub_fan = getattr(self, "_fan_listener", None)
            if unsub_fan is not None:
                unsub_fan()
                self._fan_listener = None

            # Cancel OUR OWN DHW boost on unload. Nothing else does: a reload or restart mid-boost
            # otherwise leaves the temporary-lux switch ON until NIBE's timeout, running a
            # high-temperature cycle nobody asked for and nobody is left to stop. Only ours - a
            # boost the owner started from the pump panel is none of our business.
            await self._cancel_our_dhw_boost()

            # Save learning state
            if self.adaptive_learning or self.thermal_predictor or self.weather_learner:
                await self._save_learned_data(
                    self.adaptive_learning, self.thermal_predictor, self.weather_learner
                )
                _LOGGER.debug("Saved learning data")

            # Save effect tracking state
            if self.effect:
                await self.effect.async_save()
                _LOGGER.debug("Saved effect tracking data")

            _LOGGER.info("Coordinator shutdown complete")

        except (OSError, RuntimeError, ValueError) as err:
            _LOGGER.error("Error during coordinator shutdown: %s", err, exc_info=True)
            # Don't raise - allow shutdown to complete

    async def _async_update_data(self) -> dict[str, object]:
        """Home Assistant's READ hook. Reads the world and decides. It NEVER writes.

        Public and debounced, so anything may refresh it (a reload, an options change, a
        bookkeeping service). Writes belong to the control loop `_do_aligned_refresh`; services
        that mean to command the pump call `async_refresh_and_apply`.

        It waits for a control cycle in flight, and the engine records nothing of its decision:
        what the engine keeps between decisions is the control cycle's. Outside the lock, a refresh
        landing in a cycle ran two decisions at once and recorded a second degree-minute sample.

        tests/unit/coordinator/test_one_writer_at_a_time.py,
        tests/unit/optimization/test_a_read_decides_without_recording.py
        """
        async with self._control_lock:
            return await self._read_and_decide(apply=False)

    async def async_refresh_and_apply(self, *, explicit_command: bool = False) -> None:
        """Read, decide, and DRIVE THE PUMP. For services that genuinely command it.

        force_offset and boost_heating mean what they say and must land immediately, not at the
        next aligned tick. Bookkeeping services must NOT use this - they call
        `async_request_refresh()`, which reads and decides but writes nothing.
        """
        self.data = await self._drive_the_pump(explicit_command=explicit_command)
        self.async_set_updated_data(self.data)

    async def _drive_the_pump(
        self, *, explicit_command: bool = False, scheduled: bool = False
    ) -> dict[str, object]:
        """The write path. Its sole owner, and the only place `apply=True` is passed.

        The aligned control loop and an explicit-command service both reach the pump, and both
        await freely; without _control_lock a forced offset and an in-flight aligned decision
        race, and the older decision can overwrite the newer write (and corrupt _apply_offset's
        read-then-write rate limiting). A read-only refresh takes the lock too (_async_update_data).

        tests/unit/coordinator/test_one_writer_at_a_time.py

        Args:
            explicit_command: A user command - see _read_and_decide.
            scheduled: The aligned control loop's own cycle, which keeps the books.
        """
        async with self._control_lock:
            return await self._read_and_decide(
                apply=True,
                explicit_command=explicit_command,
                scheduled=scheduled,
            )

    def _report_no_price_source(self, reason: str) -> None:
        """Tell the user, in the UI, that price optimisation is not running.

        A _LOGGER.warning is not telling anyone. The user has `enable_price_optimization` switched
        on and believes the integration is trading on price; without a price source it simply is
        not, and nothing on screen says so (audit F-123).
        """
        if self._price_issue_active:
            return

        _LOGGER.warning(
            "No electricity price data (%s) - price optimization is NOT running", reason
        )
        async_create_issue(
            self.hass,
            DOMAIN,
            PRICE_SOURCE_ISSUE_ID,
            is_fixable=False,
            severity=IssueSeverity.WARNING,
            translation_key=PRICE_SOURCE_ISSUE_ID,
        )
        self._price_issue_active = True

    def _raise_dhw_control_issue(self) -> None:
        """Tell the user, in the UI, that hot-water optimisation is not running.

        They have `enable_hot_water_optimization` switched on, the DHW sensors are populated, and
        one of them is showing the time of a boost that will never happen.
        """
        if self._dhw_issue_active:
            return

        _LOGGER.warning(
            "No temporary-lux entity configured - hot-water optimization is NOT running. MyUplink "
            "provides a temporary-lux switch on F-series pumps (parameter 50004), and a generic Modbus "
            "switch on register 48132 works too; nibe_heatpump exposes 48132 as a select on F-series, "
            "SMO and VVM pumps, which needs an input_boolean helper bridge, and More hot water "
            "(40698) as a number on the S-series. Choose the switch, the helper or the number "
            "under Reconfigure."
        )
        async_create_issue(
            self.hass,
            DOMAIN,
            DHW_CONTROL_ISSUE_ID,
            is_fixable=False,
            severity=IssueSeverity.WARNING,
            translation_key=DHW_CONTROL_ISSUE_ID,
        )
        self._dhw_issue_active = True

    def _clear_dhw_control_issue(self) -> None:
        """A lux switch has appeared. Deliberately NOT guarded on the flag - see below."""
        async_delete_issue(self.hass, DOMAIN, DHW_CONTROL_ISSUE_ID)
        self._dhw_issue_active = False

    def _clear_price_source_issue(self) -> None:
        """Prices are flowing again.

        Deliberately NOT guarded on `_price_issue_active`: that flag resets to False on restart
        while the repair issue, which HA persists in its own registry, stays raised - so guarding
        the delete would leave the issue up forever after a restart. `async_delete_issue` is a
        no-op when nothing is raised.
        """
        async_delete_issue(self.hass, DOMAIN, PRICE_SOURCE_ISSUE_ID)
        self._price_issue_active = False

    async def _read_and_decide(
        self,
        apply: bool,
        explicit_command: bool = False,
        scheduled: bool = False,
    ) -> dict[str, object]:
        """Fetch data and calculate optimal offset.

        Args:
            apply: Whether to drive the heat pump with the resulting decision. Only the control
                loop and the services that explicitly command the pump may pass True.
            explicit_command: A user command that bypasses startup observation and ordinary write
                cooldown. The decision engine's absolute safety floor still applies.
            scheduled: The aligned control loop's own cycle: the only one that books an interval
                of savings and a learning observation.

        This method:
        1. Gathers data from all sources (with graceful degradation)
        2. Runs optimization algorithm
        3. Returns updated state for all entities

        Returns:
            Dictionary containing:
            - nibe: Current NIBE state
            - price: Spot price data (native 15-min intervals)
            - weather: Weather forecast
            - decision: Optimization decision with offset and reasoning
            - offset: Current heating curve offset
            - peak_today: Today's power peak
            - peak_this_month: This month's highest peak
        """
        _LOGGER.debug("Starting EffektGuard data update")

        # Gather core data (NIBE - required, but allow startup grace period)
        try:
            nibe_data = await self.nibe.get_current_state()
            self.current_offset = float(nibe_data.current_offset)
            # As the pump reported it: a write below replaces it in nibe_data.
            register_read = self.current_offset
            if apply:
                self._control_cycles += 1
            _LOGGER.debug(
                "NIBE data retrieved: indoor %.1f°C, outdoor %.1f°C, flow %.1f°C, DM %.0f",
                nibe_data.indoor_temp,
                nibe_data.outdoor_temp,
                nibe_data.flow_temp,
                nibe_data.degree_minutes,
            )

            # Mark first successful update
            if not self._first_successful_update:
                self._first_successful_update = True
                self._startup_grace_attempts = 0
                _LOGGER.info("EffektGuard fully initialized - NIBE entities available")

            # Update compressor health monitoring (Oct 19, 2025)
            # Context-aware monitoring (Oct 23, 2025): DHW vs space heating
            if nibe_data.compressor_hz is not None:
                # Determine heating mode for context-aware compressor monitoring
                # DHW heating runs at higher Hz (50°C target) than space heating (25-35°C)
                heating_mode = (
                    "dhw"
                    if hasattr(nibe_data, "is_hot_water") and nibe_data.is_hot_water
                    else "space"
                )

                self.compressor_stats = self.compressor_monitor.update(
                    nibe_data.compressor_hz, nibe_data.timestamp, heating_mode
                )
                if self.compressor_stats:
                    risk_level, risk_reason = self.compressor_monitor.assess_risk(
                        self.compressor_stats
                    )
                    _LOGGER.debug(
                        "Compressor: %d Hz (1h avg: %.0f, 6h avg: %.0f, mode: %s) - %s: %s",
                        self.compressor_stats.current_hz,
                        self.compressor_stats.avg_1h,
                        self.compressor_stats.avg_6h,
                        heating_mode,
                        risk_level,
                        risk_reason,
                    )
            else:
                _LOGGER.debug("Compressor Hz not available from NIBE adapter")

        except (UpdateFailed, AttributeError, KeyError, ValueError, TypeError) as err:
            # During startup, MyUplink entities may not be ready yet (takes ~45-50 seconds)
            # Gracefully handle this by returning minimal data until entities are available
            if not self._first_successful_update:
                if explicit_command:
                    # The grace is the control loop's. A command answered with the startup data
                    # reported success while nothing was read or written, and its override stayed
                    # armed for the first ordinary cycle to apply.
                    raise HomeAssistantError(
                        f"The heat pump has not answered yet, so nothing was written: {err}"
                    ) from err

                self._startup_grace_attempts += 1

                if self._startup_grace_attempts > STARTUP_MAX_GRACE_ATTEMPTS:
                    # The grace period is over. A heat pump that has not appeared by now is not
                    # slow, it is missing - a wrong entity, or none configured at all - and saying
                    # "still starting up" forever leaves the entry green while nothing is read and
                    # nothing is controlled.
                    _LOGGER.error(
                        "NIBE entities never became available after %d attempts (~%d minutes). "
                        "Check that the configured entities exist and their integration is "
                        "loaded. Last error: %s",
                        self._startup_grace_attempts - 1,
                        (self._startup_grace_attempts - 1) * UPDATE_INTERVAL_MINUTES,
                        err,
                    )
                    raise UpdateFailed(
                        f"NIBE entities unavailable after "
                        f"{self._startup_grace_attempts - 1} attempts: {err}"
                    ) from err

                _LOGGER.info(
                    "Waiting for NIBE entities to become available: %s "
                    "(this is normal during HA startup, attempt %d of %d, "
                    "will retry in %d minutes)",
                    err,
                    self._startup_grace_attempts,
                    STARTUP_MAX_GRACE_ATTEMPTS,
                    UPDATE_INTERVAL_MINUTES,
                )
                # Important: even though we return early, we must keep clock-aligned scheduling
                # running. With update_interval=None, nothing else will trigger retries.
                self._schedule_aligned_refresh()
                # Minimal data so the platforms can be set up. The entities are added on it and
                # show no reading until the pump answers.
                return {
                    "nibe": None,
                    "price": None,
                    "weather": None,
                    "decision": None,
                    "offset": 0.0,
                    "peak_today": 0.0,
                    "peak_this_month": 0.0,
                    "startup_pending": True,  # Flag for entities to show proper status
                }
            # After first success, NIBE failures are real errors. Each caller reports them.
            raise HeatPumpUnreadable(f"Cannot read NIBE data: {err}") from err

        # Gather optional data with graceful degradation
        # Spot price data (native 15-minute intervals)
        try:
            price_data = await self.gespot.get_prices()
            if price_data and price_data.today:
                current_index = price_data.get_period_index(dt_util.now())
                current_price = (
                    price_data.today[current_index].price if current_index is not None else 0
                )

                # Get unit from spot price entity for accurate logging
                gespot_id: str = self.entry.data.get("gespot_entity", "")
                gespot_entity = self.hass.states.get(gespot_id) if gespot_id else None
                unit = (
                    gespot_entity.attributes.get("unit_of_measurement", "units")
                    if gespot_entity
                    else "units"
                )

                _LOGGER.debug(
                    "Spot price data retrieved: %d quarters today, current Q%d = %.2f %s",
                    len(price_data.today),
                    current_index if current_index is not None else -1,
                    current_price,
                    unit,
                )
                self._clear_price_source_issue()
            else:
                self._report_no_price_source("the price entity returned no quarters")
                price_data = None
        except (AttributeError, KeyError, ValueError, TypeError) as err:
            # Do NOT fabricate. A flat fallback (the old one returned 96 quarters priced 1.0)
            # classifies NORMAL and casts a real price vote, dragging the aggregate offset down on
            # a number nobody measured - +1.00 °C became +0.27 °C (F-123, same class as
            # F-013/F-014). None is honest: the price layer abstains and the thermal, comfort and
            # safety layers decide on their own.
            self._report_no_price_source(str(err))
            price_data = None

        # Weather forecast
        try:
            weather_data = await self.weather.get_forecast()
            if weather_data:
                _LOGGER.debug(
                    "Weather data retrieved: current %.1f°C, %d hours forecast",
                    weather_data.current_temp,
                    len(weather_data.forecast_hours),
                )
            else:
                _LOGGER.debug("Weather forecast not available (optional feature disabled)")
        except (HomeAssistantError, AttributeError, KeyError, ValueError, TypeError) as err:
            # Weather is OPTIONAL - never let it take the whole update down.
            # HomeAssistantError was missing here: weather.get_forecasts raises it for any
            # entity without an hourly forecast, and it is not a subclass of the others.
            _LOGGER.info("Weather forecast unavailable: %s", err)
            weather_data = None

        # Check for day change and save yesterday's peak
        now = dt_util.now()
        if not hasattr(self, "_last_update_date"):
            self._last_update_date = now.date()

        if now.date() != self._last_update_date:
            # New day detected - save yesterday's peak and reset
            self.yesterday_peak = self.peak_today
            _LOGGER.info(
                "Day change detected: Yesterday's peak was %.2f kW, resetting daily peak",
                self.yesterday_peak,
            )

            # A valid zero day belongs in the average too. Missing inputs do not.
            if self._daily_spot_comparison_observed:
                self.savings_calculator.record_spot_savings(self._daily_spot_savings)
                _LOGGER.info(
                    "Recorded daily price-timing comparison: %.2f SEK",
                    self._daily_spot_savings,
                )
            self._daily_spot_savings = 0.0  # Reset for new day
            self._daily_spot_comparison_observed = False

            # A new day may also be a new MONTH. The effect tariff bills a monthly peak, so
            # last month's peaks must not carry over into this one - an instance that stays up
            # across a month boundary would otherwise bill against a stale threshold.
            month_changed = (now.year, now.month) != (
                self._last_update_date.year,
                self._last_update_date.month,
            )
            if month_changed:
                self.effect.prune_peaks_for_current_month()
                _LOGGER.info(
                    "Month change detected: pruned previous month's peaks, "
                    "monthly peak reset to %.2f kW",
                    self.peak_this_month,
                )

            # Reset daily peak for new day
            self.peak_today = 0.0
            self.peak_today_time = None
            self.peak_today_source = "unknown"
            self.peak_today_period = None
            self._last_update_date = now.date()

        # Before the decision: the effect layer reads this cycle's power, and the day's and the
        # month's peaks as they stand after it.
        await self._update_peak_tracking(nibe_data)

        # Check if DHW is active (EITHER is_hot_water sensor OR temp_lux switch)
        # When NIBE heats DHW, flow temp reads charging temp (45-60°C), not space heating
        is_hot_water = nibe_data.is_hot_water if hasattr(nibe_data, "is_hot_water") else False
        temp_lux_active = False
        if self.temp_lux_entity:
            lux_state = self.hass.states.get(self.temp_lux_entity)
            temp_lux_active = bool(hot_water_boost_is_on(self.temp_lux_entity, lux_state))

        # Unified DHW active state: either source means DHW is heating
        dhw_is_active = is_hot_water or temp_lux_active

        # Track DHW transition: active → inactive triggers weather layer cooldown
        # When DHW stops, flow temp remains elevated - needs cooldown period
        # Uses DHW_WEATHER_COOLDOWN_MINUTES (30 min) before weather comp re-enables
        # Stamped in UTC: the cooldown and the cycle duration are elapsed times
        if self.dhw_was_active and not dhw_is_active:
            self.dhw_heating_end = dt_util.utcnow()
            _LOGGER.info(
                "DHW heating stopped - triggering weather layer cooldown (%d min)",
                DHW_WEATHER_COOLDOWN_MINUTES,
            )
        elif not self.dhw_was_active and dhw_is_active:
            self.dhw_heating_start = dt_util.utcnow()
            _LOGGER.info(
                "DHW heating started (is_hot_water=%s, temp_lux=%s)",
                is_hot_water,
                temp_lux_active,
            )
        self.dhw_was_active = dhw_is_active

        # Run optimization decision engine
        is_grace_period = False

        # Check if optimization is enabled (master switch)
        optimization_enabled = self.entry.data.get("enable_optimization", True)
        if not optimization_enabled:
            _LOGGER.info("Optimization disabled by user - maintaining neutral offset")
            if price_data:
                self.engine.price.update_prices(price_data)  # the engine, below, does it otherwise
            decision = OptimizationDecision(
                offset=0.0,
                reasoning="Optimization disabled by user",
                layers=[],
            )
        else:
            try:
                # The effect layer needs INSTANTANEOUS power to judge how close the current
                # quarter is to the monthly peak. Passing peak_today here (a daily maximum
                # that only ratchets upward until midnight) made a single morning spike pin
                # the effect layer to CRITICAL - weight 1.0, offset -3.0 - for the rest of
                # the day, even with the compressor idle.
                if self.current_power_kw is None or self.current_power_kw < 0:
                    # None without a measurement this cycle: a configured meter that has not
                    # answered since start-up or has gone silent, an install with only the
                    # compressor-Hz estimate, or a failed read. Each is reported where it arises
                    # (_update_peak_tracking); here it would repeat every cycle.
                    _LOGGER.debug(
                        "No valid power measurement (%s) - disabling peak protection this "
                        "cycle rather than acting on a guess.",
                        self.current_power_kw,
                    )
                    current_power_for_decision = 0.0  # Disable peak protection
                else:
                    # LIKE FOR LIKE: the monthly record is a PERIOD MEAN, so the layer is
                    # compared against the 15-minute period this cycle projects to, not the
                    # instant. A five-minute oven spike early in the period projects small;
                    # the same spike at :12 has already committed most of the period.
                    current_power_for_decision = self._billing_period.projected_period_mean(
                        dt_util.now(), self.current_power_kw
                    )

                if apply:
                    # The pump's own hot-water priority, not the temporary-lux switch: lux is a timed
                    # comfort mode that stays on for hours after the tank is charged, while the
                    # compressor is back on space heating and saturation must still be seen. None
                    # (nothing reads the priority) pauses it as hot water does: a charge looks the same.
                    self.compressor_saturation.update(
                        nibe_data,
                        hot_water=is_hot_water,
                        airflow_enhanced=bool(await self.nibe.is_enhanced_ventilation_active()),
                    )

                decision = await self.hass.async_add_executor_job(
                    # Only a decision that may drive the pump records: see _async_update_data.
                    partial(
                        self.engine.calculate_decision, record=apply, cycle=self._control_cycles
                    ),
                    nibe_data,
                    price_data,
                    weather_data,
                    self.peak_this_month,  # Monthly peak threshold to protect
                    current_power_for_decision,  # Current whole-house power consumption
                    dhw_is_active,  # DHW heating active - skip weather comp
                    self.dhw_heating_end,  # When DHW last stopped - for cooldown
                    self.compressor_saturation.saturated,  # Do not raise a flat-out compressor
                )

                # Startup grace period: lockout + observation cycles
                now = dt_util.utcnow()

                if explicit_command and decision.is_manual_override:
                    _LOGGER.info("Explicit user command bypasses startup observation")
                elif now < self._startup_grace_timeout:
                    # Phase 1: Time-based lockout
                    secs_left = int((self._startup_grace_timeout - now).total_seconds())
                    is_grace_period = True
                    _LOGGER.info(
                        "Startup Lockout (%ds): Observing. Decision: %.1f°C (%s)",
                        secs_left,
                        decision.offset,
                        decision.reasoning,
                    )
                    decision.reasoning = f"[Startup Lockout] {decision.reasoning}"
                elif self._startup_update_count < self._startup_grace_updates:
                    # Phase 2: Observation cycles (one per update interval). A read is not one:
                    # counted, a few reads in a row would end the observation early.
                    if apply:
                        self._startup_update_count += 1
                    is_grace_period = True
                    cycles_left = self._startup_grace_updates - self._startup_update_count
                    _LOGGER.info(
                        "Startup Observation (%d cycle%s): Observing. Decision: %.1f°C (%s)",
                        cycles_left,
                        "s" if cycles_left != 1 else "",
                        decision.offset,
                        decision.reasoning,
                    )
                    decision.reasoning = f"[Startup Observation] {decision.reasoning}"
                elif not getattr(self, "_grace_period_ended_logged", False):
                    _LOGGER.info("Startup complete - active control enabled")
                    self._grace_period_ended_logged = True
                    # Initialize volatility tracker with actual NIBE offset
                    # This prevents false "reversal" detection on first active cycle
                    nibe_offset = nibe_data.current_offset if nibe_data else 0.0
                    self._offset_volatility_tracker.record_change(
                        nibe_offset, "startup_init_from_nibe"
                    )
                    _LOGGER.debug(
                        "Volatility tracker initialized with NIBE offset: %.1f°C", nibe_offset
                    )

                _LOGGER.info(
                    "Decision: offset %.2f°C, reasoning: %s",
                    decision.offset,
                    decision.reasoning,
                )
            except (AttributeError, KeyError, ValueError, TypeError, ZeroDivisionError) as err:
                _LOGGER.error("Optimization failed: %s", err)
                # Fall back to safe operation (no offset)
                decision = get_safe_default_decision()

        # The gate between the engine and the register. Its policy - which proposals go past the
        # tracker, what a refused one publishes - is gate_offset, shared with the simulator so the
        # bench measures what the pump gets (F-142). During start-up nothing is applied, so nothing
        # is tracked; the tracker is seeded from the pump's own offset when start-up ends. A read is
        # gated as a control cycle would be, so what it publishes matches the register, and records
        # nothing, so a decision nobody applied cannot become the baseline that later reaches it.
        previous_offset = self._offset_volatility_tracker.last_offset
        previous_change = self._offset_volatility_tracker.last_change
        gated = gate_offset(
            self._offset_volatility_tracker,
            decision,
            optimization_enabled=optimization_enabled,
            track=not is_grace_period,
            record=apply,
        )
        emergency_bypass = gated.bypass if decision.is_emergency else None
        # A read, or a start-up cycle that only observes, reports nothing (utils/episode.py).
        reports = apply and not is_grace_period
        cycle = self._control_cycles
        if emergency_bypass is None and self._emergency_report.gone(cycle, reports):
            # What took its place, not a recovery: optimisation off, an override or the fallback
            # end it as well.
            _LOGGER.info(
                "No emergency decision now (indoor %.1f°C, DM %.0f): %s",
                nibe_data.indoor_temp,
                nibe_data.degree_minutes,
                decision.reasoning,
            )
        if gated.blocked:
            _LOGGER.info("Offset change blocked: %s", gated.reasoning)
            decision = OptimizationDecision(offset=gated.offset, reasoning=gated.reasoning)
        elif gated.bypass is not None:
            if emergency_bypass is None:
                level = logging.INFO
            elif self._emergency_report.seen(cycle, reports) or (
                reports and emergency_bypass != self._emergency_bypass
            ):
                level = logging.WARNING
            else:
                level = logging.DEBUG  # reported when it began
            _LOGGER.log(
                level,
                "%s: bypassing volatile check (offset %.1f°C → %.1f°C) - %s",
                gated.bypass,
                previous_offset or 0.0,
                decision.offset,
                decision.reasoning,
            )
        if reports:
            self._emergency_bypass = emergency_bypass

        self.last_decision_time = dt_util.utcnow()

        # Apply offset to the NIBE heating curve offset number entity
        # (register 47011 on F-series; MyUplink, nibe_heatpump, or template number)
        # Rate limiting (5 min) handled in nibe_adapter to prevent excessive API calls
        #
        # Accumulation logic: We track fractional offsets but only write to NIBE when
        # the integer part changes. This prevents oscillation when calculated offsets
        # hover around boundaries (e.g., 0.48 ↔ 0.52 both stay at 0°C in NIBE).
        if not apply:
            # A read, not a control cycle. Decide, publish, write nothing.
            _LOGGER.debug("Read-only refresh: decided %.2f°C, not applying", decision.offset)
        elif is_grace_period:
            _LOGGER.info("Skipping offset application during startup grace period")
        else:
            try:
                # Through the one guarded door: a coordinator whose entry has unloaded mid-refresh
                # must not get the last word on the pump. See _write_curve_offset.
                applied_offset = await self._write_curve_offset(
                    decision.offset,
                    force_write=explicit_command,
                )
                if applied_offset is not None:
                    _LOGGER.info(
                        "Applied offset %.2f°C as %d°C on NIBE",
                        decision.offset,
                        applied_offset,
                    )
                    self.last_applied_offset = float(applied_offset)
                    self.current_offset = float(applied_offset)
                    nibe_data.current_offset = float(applied_offset)
                    self.last_offset_timestamp = dt_util.utcnow()
                    self._learned_data_changed = True  # Trigger save on shutdown
                    if decision.is_manual_override:
                        self.engine.consume_manual_override()
                else:
                    _LOGGER.debug(
                        "Offset %.2f°C unchanged (NIBE offset not changed)",
                        decision.offset,
                    )
                    if explicit_command:
                        raise HomeAssistantError(
                            "The explicit heating offset did not reach the NIBE register"
                        )
            except (HomeAssistantError, AttributeError, OSError, ValueError) as err:
                _LOGGER.error("Failed to apply offset to NIBE: %s", err)
                if explicit_command:
                    raise
                # Automatic control retries on the next aligned cycle.
            finally:
                # A write that failed or was skipped is no baseline either: the gate's record is
                # taken back, so the next cycle is compared with what the pump holds.
                if not self.nibe.holds(decision.offset):
                    self._offset_volatility_tracker.last_change = previous_change

        # The books are the scheduled cycle's: one cycle, one interval. A read - anything may refresh
        # one - and a command or a switch-on between cycles each added another five minutes of
        # savings and another learning snapshot: two reads at one instant doubled the savings figure,
        # and the learned pre-heat's "day of history" counted snapshots, not time.
        if scheduled:
            self._accumulate_spot_savings(nibe_data, price_data)
            await self._record_learning_observations(
                nibe_data, weather_data, self.current_offset, register_read=register_read
            )

        # Save state periodically
        await self.effect.async_save()

        # Save learned data if changed (every hour to avoid excessive writes)
        if self._learned_data_changed:
            now = dt_util.utcnow()
            if (
                self._last_learning_save is None
                or (now - self._last_learning_save).total_seconds() > 3600
            ):
                await self._save_learned_data(
                    self.adaptive_learning,
                    self.thermal_predictor,
                    self.weather_learner,
                )
                self._last_learning_save = now
                self._learned_data_changed = False

        # Get current quarter classification from price analyzer
        # Use Home Assistant timezone-aware helper to avoid naive datetimes
        now_time = dt_util.now()
        current_quarter = price_data.get_period_index(now_time) if price_data else None
        current_classification = (
            self.engine.price.get_current_classification(current_quarter)
            if current_quarter is not None
            else None
        )

        # Calculate estimated savings
        current_price = 0.0
        if price_data and hasattr(price_data, "today") and price_data.today:
            # Get current price
            if current_quarter is not None:
                current_price = price_data.today[current_quarter].price

        # Calculate savings estimate
        savings_estimate = self._cost_comparisons()

        _LOGGER.debug(
            "Price-timing projection: %.0f SEK/month; separate peak reference: %.0f SEK; "
            "spot comparison: %.0f SEK/month (no savings attribution)",
            savings_estimate.monthly_estimate,
            savings_estimate.effect_savings,
            savings_estimate.spot_savings,
        )

        # A user's boost_dhw boost ends by its own rule on every control cycle, whatever the
        # hot-water optimiser below is doing - switched off, without a tank reading, or without a
        # decision this cycle.
        if apply:
            await self._end_user_dhw_boost_when_due(nibe_data, now_time)

        # Calculate DHW status and tracking
        dhw_decision = None  # the hot-water optimiser's decision this cycle, if it has one
        current_dhw_temp = None
        dhw_status = "not_configured"
        dhw_next_boost = None
        dhw_last_heated = self.last_dhw_heated
        dhw_recommendation = "DHW sensor not configured"
        dhw_planning_summary = "DHW sensor not configured"
        dhw_planning_details = {}

        # Debug logging for DHW sensor detection
        if nibe_data:
            _LOGGER.debug(
                "DHW sensor check: has_dhw_top_temp=%s, dhw_top_temp=%s",
                hasattr(nibe_data, "dhw_top_temp"),
                getattr(nibe_data, "dhw_top_temp", "N/A"),
            )

        if nibe_data and hasattr(nibe_data, "dhw_top_temp") and nibe_data.dhw_top_temp is not None:
            current_dhw_temp = nibe_data.dhw_top_temp

            # Use unified DHW active state (tracked earlier in update cycle)
            # dhw_was_active combines is_hot_water sensor + temp_lux switch
            is_actively_heating = self.dhw_was_active

            # Determine status using actual heating status + temperature
            if is_actively_heating:
                dhw_status = "heating"  # Compressor actively heating DHW
                # Track when we're in heating mode
                self.last_dhw_heated = now_time
                dhw_last_heated = self.last_dhw_heated
            elif current_dhw_temp < DHW_SAFETY_MIN:
                dhw_status = "low"  # Below safety minimum, waiting to heat
            elif current_dhw_temp < MIN_DHW_TARGET_TEMP:
                dhw_status = "pending"  # Below target, will heat soon
            elif current_dhw_temp < DHW_READY_THRESHOLD:
                dhw_status = "ready"  # At normal target
            else:
                dhw_status = "hot"  # Above normal (high demand met or Legionella cycle)

            # Track temperature for trend analysis
            self.last_dhw_temp = current_dhw_temp

            # A cycle NIBE ran while Home Assistant was down is in the recorder: read it once, now
            # that BT7 is bound. At start-up the entity cache holds only the configured overrides,
            # so the restore found no BT7 there and never ran.
            bt7_entity = self.nibe.entity_cache.get("dhw_top_temp")
            if bt7_entity and not self._bt7_history_read:
                self._bt7_history_read = True
                await self.dhw_optimizer.initialize_from_history(self.hass, bt7_entity)

            # A high-temperature cycle seen, or a hygiene fallback run counted, is saved at once: a
            # restart before the hourly save would otherwise forget it and run the fallback again.
            hygiene_before = (
                self.dhw_optimizer.last_legionella_boost,
                self.dhw_optimizer.last_hygiene_fallback,
            )

            # Update DHW optimizer with temperature history
            self.dhw_optimizer.update_bt7_temperature(
                current_dhw_temp, now_time, getattr(nibe_data, "is_hot_water", None)
            )

            if hygiene_before != (
                self.dhw_optimizer.last_legionella_boost,
                self.dhw_optimizer.last_hygiene_fallback,
            ):
                _LOGGER.info(
                    "Hot-water hygiene recorded - saving DHW state to persist across reboots"
                )
                await self._save_dhw_state_immediate()

            # Get DHW recommendation from optimizer with detailed planning
            dhw_result: DHWRecommendation | None = None

            try:
                dhw_result = await self._calculate_dhw_recommendation(
                    nibe_data,
                    price_data,
                    weather_data,
                    current_dhw_temp,
                    now_time,
                    record=apply,
                    cycle=self._control_cycles,
                )
                dhw_recommendation = dhw_result.recommendation
                dhw_planning_summary = dhw_result.summary
                dhw_planning_details = dhw_result.details

                # Use the optimizer's recommended start time (timezone-aware from spot price)
                # When should_heat=True, recommended_start_time is None (heating now)
                # When should_heat=False, recommended_start_time is a future timestamp
                #   (guaranteed by DHWScheduleDecision dataclass validation)
                dhw_next_boost = dhw_planning_details.get("recommended_start_time")

                # Set schedule_status for UI display
                if dhw_result.decision:
                    if dhw_result.decision.should_heat:
                        dhw_planning_details["schedule_status"] = "heating_now"
                    else:
                        # Dataclass validation guarantees recommended_start_time exists
                        dhw_planning_details["schedule_status"] = "scheduled"
                else:
                    # Edge case: no decision (shouldn't happen in normal operation)
                    dhw_planning_details["schedule_status"] = "unknown"
            except (AttributeError, KeyError, ValueError, TypeError, ZeroDivisionError) as e:
                _LOGGER.error(
                    "DHW recommendation calculation failed: %s. "
                    "Optimization continues without DHW recommendations.",
                    e,
                    exc_info=True,
                )
                dhw_recommendation = f"DHW calculation error: {str(e)[:50]}"
                dhw_planning_summary = "Error calculating DHW planning"
                dhw_planning_details = {}
                # Don't fail entire coordinator update for DHW subsystem issue
                # Core heating optimization continues to work

            if dhw_result is not None:
                dhw_decision = dhw_result.decision
        else:
            # DHW sensor not available - provide basic recommendation
            if nibe_data:
                _LOGGER.warning(
                    "DHW sensor (BT7) not found - ensure your NIBE integration "
                    "exposes the BT7/40013 sensor (enable the entity in "
                    "nibe_heatpump/MyUplink) or select it manually via "
                    "Reconfigure in EffektGuard"
                )
                dhw_recommendation = "DHW sensor not found - check NIBE integration"
                dhw_planning_summary = "DHW sensor not found"
                dhw_planning_details = {}
            else:
                _LOGGER.warning("NIBE data not available")
                dhw_recommendation = "NIBE data unavailable"
                dhw_planning_summary = "NIBE data unavailable"
                dhw_planning_details = {}

        # Apply DHW control (if hot water optimization enabled) - with or without a decision: no
        # decision (no tank reading, or the optimiser failed) stops a boost the optimiser started.
        if optimization_enabled and self.entry.data.get("enable_hot_water_optimization", False):
            if not apply:
                _LOGGER.debug("Read-only refresh: not applying DHW control")
            elif is_grace_period:
                _LOGGER.info("Skipping DHW control during startup grace period")
            else:
                await self._apply_dhw_control(dhw_decision, current_dhw_temp, now_time)
        elif apply:
            # Hot-water optimisation switched off: nothing decides on the optimiser's boost any more.
            await self._stop_our_unsupervised_boost("hot-water optimisation is off")

        # Get temperature trend from thermal predictor
        temperature_trend_data = self.thermal_predictor.get_current_trend()
        outdoor_trend_data = self.thermal_predictor.get_outdoor_trend()

        # Evaluate and control airflow for exhaust air heat pumps (F750/F730)
        airflow_decision = None
        if self.airflow_optimizer and nibe_data:
            try:
                target_temp = self.held_target

                airflow_decision = self.airflow_optimizer.evaluate_from_nibe(
                    nibe_data=nibe_data,
                    target_temp=target_temp,
                    thermal_trend=temperature_trend_data,
                )

                # Log airflow decision details
                _LOGGER.debug(
                    "Airflow decision: %s (enhance=%s, gain=%.2f kW, indoor=%.1f°C, "
                    "compressor=%d Hz, outdoor=%.1f°C)",
                    airflow_decision.reason,
                    airflow_decision.should_enhance,
                    airflow_decision.expected_gain_kw,
                    nibe_data.indoor_temp,
                    nibe_data.compressor_hz or 0,
                    nibe_data.outdoor_temp,
                )

                # Apply control only if airflow optimization is enabled (like DHW)
                airflow_enabled = self.entry.data.get(CONF_ENABLE_AIRFLOW_OPTIMIZATION, False)
                if airflow_enabled:
                    if not optimization_enabled:
                        _LOGGER.debug("Optimization disabled - not applying airflow control")
                    elif not apply:
                        _LOGGER.debug("Read-only refresh: not applying airflow control")
                    elif is_grace_period:
                        _LOGGER.info("Skipping airflow control during startup grace period")
                    else:
                        await self._apply_airflow_decision(airflow_decision)
                else:
                    _LOGGER.debug("Airflow optimization disabled - not applying control")
                    if await self.nibe.is_enhanced_ventilation_active() is False:
                        self._fan_left_alone = True

            except (AttributeError, ValueError, TypeError) as err:
                _LOGGER.warning("Airflow evaluation failed: %s", err)
                # Continue without airflow optimization

        # Ensure aligned scheduling is always active
        # This handles both first update AND event-triggered refreshes (e.g., power sensor)
        # that could otherwise break the scheduling chain
        self._schedule_aligned_refresh()

        return {
            "nibe": nibe_data,
            "price": price_data,
            "weather": weather_data,
            "thermal": self.engine.thermal,  # Thermal model for predictions
            "thermal_trend": temperature_trend_data,  # Temperature trend from predictor
            "outdoor_trend": outdoor_trend_data,  # Outdoor temperature trend
            "decision": decision,
            "offset": self.current_offset,
            "peak_today": self.peak_today,
            "peak_this_month": self.peak_this_month,
            "current_quarter": current_quarter,
            "current_classification": current_classification,
            "savings": savings_estimate,  # Legacy key: separate descriptive cost comparisons
            "compressor_stats": self.compressor_stats,  # Compressor Hz monitoring (Oct 19, 2025)
            "dhw_status": dhw_status,
            "dhw_next_boost": dhw_next_boost,
            "dhw_last_heated": dhw_last_heated,
            "dhw_heating_start": self.dhw_heating_start,
            "dhw_heating_end": self.dhw_heating_end,
            "dhw_recommendation": dhw_recommendation,
            "dhw_planning_summary": dhw_planning_summary,  # Human-readable summary
            "dhw_planning": dhw_planning_details,  # Detailed machine-readable data
            "airflow_decision": airflow_decision,  # Airflow enhancement decision (F750/F730)
        }

    async def _calculate_dhw_recommendation(
        self,
        nibe_data,
        price_data,
        weather_data,
        current_dhw_temp: float,
        now_time: datetime,
        record: bool = True,
        cycle: int | None = None,
    ) -> DHWRecommendation:
        """Calculate DHW heating recommendation with detailed planning.

        Thin wrapper that gathers HA-specific data and delegates to
        dhw_optimizer.calculate_recommendation() for pure logic.

        Args:
            nibe_data: Current NIBE state
            price_data: Spot price data
            weather_data: Weather forecast
            current_dhw_temp: Current DHW temperature (°C)
            now_time: Current datetime
            record: False for a read-only refresh, which reports nothing
            cycle: This control cycle's number (utils/episode.py)

        Returns:
            DHWRecommendation with recommendation text and detailed planning info
        """
        # Gather HA-specific data
        target_indoor = self.held_target
        if nibe_data and not getattr(nibe_data, "indoor_temp_valid", True):
            # No room to judge: under a target above the placeholder it read as too cold all winter
            target_indoor = nibe_data.indoor_temp

        # Get thermal trend from predictor
        thermal_trend = self.thermal_predictor.get_current_trend() if self.thermal_predictor else {}
        trend_rate = thermal_trend.get("rate_per_hour", 0.0)

        # Get price classification and volatility
        current_quarter = price_data.get_period_index(now_time) if price_data else None
        price_classification = (
            self.engine.price.get_current_classification(current_quarter)
            if current_quarter is not None
            else "normal"
        )

        # Get price periods
        price_periods = []
        if price_data:
            price_periods = price_data.today + price_data.tomorrow

        # Extract basic data from NIBE state
        thermal_debt = nibe_data.degree_minutes if nibe_data else DM_THRESHOLD_START
        space_heating_demand = (
            nibe_data.power_kw if nibe_data and nibe_data.power_kw is not None else 0.0
        )
        if getattr(nibe_data, "power_is_estimated", False) and nibe_data.is_hot_water:
            # Estimated from the supply line, which the hot-water charge itself has heated to 50-55
            # °C. Read as space heating demand it stopped the boost, to start another later.
            space_heating_demand = 0.0
        outdoor_temp = nibe_data.outdoor_temp if nibe_data else 0.0
        indoor_temp = nibe_data.indoor_temp if nibe_data else DEFAULT_INDOOR_TEMP

        # Get climate zone name
        climate_zone_name = None
        if self.engine.climate_detector:
            climate_zone_name = self.engine.climate_detector.zone_info.name
        else:
            # `hass.components` was removed from Home Assistant; the type: ignore that used to sit
            # here claimed a stubs gap and was hiding a real AttributeError (audit F-068).
            async_create(
                self.hass,
                "EffektGuard could not detect your climate zone. "
                "Using balanced thermal debt thresholds. "
                "Configure latitude in integration settings for optimal climate-aware operation.",
                title="EffektGuard Configuration Recommended",
                notification_id="effektguard_climate_detection_missing",
            )

        # Get weather current temp for opportunity detection
        weather_current_temp = None
        if weather_data and hasattr(weather_data, "current_temp"):
            weather_current_temp = weather_data.current_temp

        # Get DHW amount from NIBE state for scheduled amount check (RULE 0)
        dhw_amount_minutes = nibe_data.dhw_amount_minutes if nibe_data else None

        # Get weather forecast for predictive pre-heating
        weather_forecast = None
        if weather_data and hasattr(weather_data, "forecast_hours"):
            weather_forecast = weather_data.forecast_hours

        # Call pure logic in dhw_optimizer (volatility calculated internally)
        result = self.dhw_optimizer.calculate_recommendation(
            current_dhw_temp=current_dhw_temp,
            thermal_debt=thermal_debt,
            space_heating_demand=space_heating_demand,
            outdoor_temp=outdoor_temp,
            indoor_temp=indoor_temp,
            target_indoor=target_indoor,
            price_classification=price_classification,
            current_time=now_time,
            price_periods=price_periods,
            thermal_trend_rate=trend_rate,
            climate_zone_name=climate_zone_name,
            weather_current_temp=weather_current_temp,
            price_data=price_data,
            dhw_amount_minutes=dhw_amount_minutes,
            weather_forecast=weather_forecast,
            record=record,
            cycle=cycle,
        )

        return result

    async def _apply_airflow_decision(self, decision) -> None:
        """Apply automatic ventilation control based on airflow optimizer decision.

        Controls NIBE enhanced ventilation switch for exhaust air heat pumps (F750/F730).
        When enhanced airflow is beneficial, turns on increased ventilation to extract
        more heat from exhaust air. When not beneficial, returns to normal.

        Based on thermodynamic calculations:
        - Enhanced airflow extracts more heat from exhaust air
        - COP improves ~20% with warmer evaporator
        - Trade-off is ventilation penalty (more cold air to heat)

        Automatic stop conditions:
        - Indoor temp reaches target
        - Indoor trend turns positive (> +0.1°C/h)
        - Compressor drops below threshold
        - Maximum duration reached
        - Outdoor temp drops below -15°C (penalty exceeds gains)

        Args:
            decision: FlowDecision from airflow optimizer
        """
        # Check if enhanced ventilation is currently active
        is_enhanced = await self.nibe.is_enhanced_ventilation_active()

        if is_enhanced is None:
            _LOGGER.debug("Ventilation control unavailable - no ventilation switch found")
            return

        now = dt_util.utcnow()

        # Bound the fan in BOTH directions or it cycles forever: a decision oscillating around its
        # threshold (what a marginal COP gain does) otherwise flips it every tick, and on an
        # exhaust-air F750 each flip perturbs the source air the compressor draws from. The
        # optimizer's own `duration_minutes` (15-60 min by deficit) is the minimum run time, and a
        # minimum rest at normal speed bounds the other direction.
        if decision.should_enhance:
            if is_enhanced:
                _LOGGER.debug("Ventilation already enhanced - %s", decision.reason)
                return

            resting_since = self._airflow_normal_since
            if resting_since is not None:
                rested = (now - resting_since).total_seconds() / 60
                if rested < NIBE_VENTILATION_MIN_REST_DURATION:
                    _LOGGER.debug(
                        "Ventilation: at normal for only %d of %d min - not re-enhancing yet",
                        int(rested),
                        NIBE_VENTILATION_MIN_REST_DURATION,
                    )
                    return

            if await self._write_enhanced_ventilation(True):
                self._airflow_enhance_start = now
                self._airflow_normal_since = None
                self._fan_left_alone = False
                # The optimizer's own recommendation, floored so a decision that carries no
                # duration still cannot produce a five-minute burst.
                self._airflow_enhance_minutes = max(
                    decision.duration_minutes, NIBE_VENTILATION_MIN_ENHANCED_DURATION
                )
                _LOGGER.info(
                    "🌀 Ventilation ENHANCED: ON for at least %d min (+%.2f kW gain) - %s",
                    self._airflow_enhance_minutes,
                    decision.expected_gain_kw,
                    decision.reason,
                )
            return

        if not is_enhanced:
            _LOGGER.debug("Ventilation at normal - %s", decision.reason)
            return

        if self._airflow_enhance_start is not None:
            elapsed = (now - self._airflow_enhance_start).total_seconds() / 60
            if elapsed < self._airflow_enhance_minutes:
                _LOGGER.debug(
                    "Ventilation: keeping enhanced for %d more min (the optimizer asked for %d)",
                    int(self._airflow_enhance_minutes - elapsed),
                    self._airflow_enhance_minutes,
                )
                return

        if await self._write_enhanced_ventilation(False):
            self._airflow_enhance_start = None
            self._airflow_normal_since = now
            _LOGGER.info("🌀 Ventilation NORMAL: OFF - %s", decision.reason)

    def _is_dhw_start_rate_limited(self, now_time: datetime) -> bool:
        """True if the last hot-water boost started too recently to start another.

        Guards STARTS only. A stop must never be deferred - see _apply_dhw_control.

        Args:
            now_time: Current datetime

        Returns:
            True when a new DHW boost must not be started yet
        """
        if self._last_dhw_control_time is None:
            return False

        minutes_since_last = seconds_between(self._last_dhw_control_time, now_time) / 60
        if minutes_since_last < DHW_CONTROL_MIN_INTERVAL_MINUTES:
            _LOGGER.debug(
                "DHW start rate limited: %.1f min since the last start (min %d min)",
                minutes_since_last,
                DHW_CONTROL_MIN_INTERVAL_MINUTES,
            )
            return True

        return False

    async def _apply_dhw_control(
        self, decision, current_dhw_temp: float | None, now_time: datetime
    ) -> None:
        """Apply automatic DHW control based on optimizer decision.

        Controls NIBE temporary lux switch to heat or block DHW based on
        pre-calculated decision from optimizer.

        Args:
            decision: DHWScheduleDecision from optimizer (reused from recommendation), or None
                when the optimiser has none this cycle
            current_dhw_temp: Current DHW temperature, None without a reading
            now_time: Current datetime
        """
        # Check temporary lux entity
        if not self.temp_lux_entity:
            # A _LOGGER.debug is not telling anyone, and this is a whole feature silently doing
            # nothing. MyUplink offers temporary lux as a switch (parameter 50004, F-series), as can
            # a generic Modbus switch on 48132; nibe_heatpump exposes 48132 as a select (F-series,
            # SMO, VVM) that needs a helper bridge, a number for the S-series - while the UI goes
            # on showing a hot-water status, a recommendation and a SCHEDULED START TIME that can
            # never fire. Exactly the case the price-source repair issue was created for.
            self._raise_dhw_control_issue()
            return

        self._clear_dhw_control_issue()

        # A user-commanded boost (boost_dhw) is not the optimiser's: while its window is open the
        # optimiser neither stops it nor applies its own abort conditions to it. Its duration and
        # its safety stop are _end_user_dhw_boost_when_due's, on every control cycle.
        if self._service_boost_until is not None:
            _LOGGER.debug(
                "User DHW boost active until %s - the optimiser leaves it alone",
                self._service_boost_until,
            )
            return

        # Get current state of temporary lux switch
        temp_lux_state = self.hass.states.get(self.temp_lux_entity)
        if not temp_lux_state:
            _LOGGER.warning("Temporary lux entity %s not found", self.temp_lux_entity)
            return
        is_lux_on = hot_water_boost_is_on(self.temp_lux_entity, temp_lux_state)
        if is_lux_on is None:
            # Unavailable or unknown says nothing about the boost: it keeps its owner, and nothing
            # is started or stopped on it. The next reading decides.
            _LOGGER.debug(
                "Temporary lux is %s - no hot-water control this cycle", temp_lux_state.state
            )
            return

        # The optimiser stops only a boost EffektGuard started, as the unload cleanup does. A lux the
        # household switched on - on the pump's panel, in MyUplink, by its own automation - used to
        # be turned off at the next cycle by any decision not to heat. Off, by anyone, ends ours: a
        # household boost started after it is not mistaken for it.
        if not is_lux_on:
            self._lux_turned_off()
        elif not self._lux_boost_is_ours:
            _LOGGER.debug("Temporary lux is on and EffektGuard did not start it - leaving it alone")
            return

        # Our boost runs while the optimiser decides to heat. Without a decision - BT7 unavailable,
        # stale or unreadable, or the optimiser failed - nothing supervises it: it used to run on
        # unchecked until BT7 returned or NIBE's own lux timeout. Stop it, inside its minimum run
        # too - nothing tells whether the house needs the compressor - and start nothing.
        if decision is None:
            if is_lux_on:
                _LOGGER.warning(
                    "DHW control: no hot-water decision this cycle (no tank reading, or the "
                    "optimiser failed) - stopping the temporary lux EffektGuard started"
                )
                await self._set_temporary_lux(False)
            return

        # Use pre-calculated decision from _calculate_dhw_recommendation()
        # This avoids duplicate optimizer calls and log spam
        # Get thermal_debt and indoor_temp from coordinator data for abort conditions
        thermal_debt = (
            self.data.get("dhw_planning", {}).get("thermal_debt", 0.0)
            if self.last_update_success and hasattr(self, "data") and self.data is not None
            else 0.0
        )
        indoor_temp = (
            self.data.get("dhw_planning", {}).get("indoor_temperature", DEFAULT_INDOOR_TEMP)
            if self.last_update_success and hasattr(self, "data") and self.data is not None
            else DEFAULT_INDOOR_TEMP
        )
        target_indoor = self.held_target

        # EffektGuard's own boost runs DHW_MIN_RUN_MINUTES at least: each start runs the compressor
        # near full speed, and short runs wear it. Inside that only safety ends it - a refusal for
        # the house (decision.for_safety), or a thermal-debt or indoor abort condition. To the
        # minute: the cycles that check it are five minutes apart, give or take the seconds each
        # takes to reach this point, and the third after the start ends it.
        in_minimum_run = (
            is_lux_on
            and self._lux_boost_started_at is not None
            and round(seconds_between(self._lux_boost_started_at, now_time) / 60)
            < DHW_MIN_RUN_MINUTES
        )

        # ABORT MONITORING: If DHW is currently heating, check abort conditions
        # This allows us to stop DHW early if conditions deteriorate (thermal debt, indoor temp)
        # thermal_debt and indoor_temp from coordinator data (same as used in decision calculation)
        if is_lux_on and decision.abort_conditions:
            should_abort, abort_reason = self.dhw_optimizer.check_abort_conditions(
                decision.abort_conditions,
                thermal_debt,
                indoor_temp,
                target_indoor,
                current_dhw_temp,
                safety_only=in_minimum_run,
            )

            if should_abort:
                _LOGGER.warning(
                    "DHW heating aborted early: %s. Stopping DHW to prioritize space heating.",
                    abort_reason,
                )
                # Stop through the owned door so `_lux_boost_is_ours` is cleared.
                await self._set_temporary_lux(False)
                return  # Exit early - abort handled

        # Apply control decision.
        #
        # RATE LIMITING APPLIES TO STARTS ONLY - never to stops. Rate-limiting a stop would strand
        # an in-progress DHW cycle (the limiter's clock is started by the turn-ON, so the interval
        # runs from the start of the very cycle being stopped), holding the compressor away from
        # space heating while thermal debt deepened. Stopping the boost cannot harm the pump, and
        # oscillation stays bounded because the next START is still rate limited.
        if decision.should_heat and not is_lux_on:
            if self._is_dhw_start_rate_limited(now_time):
                return
            # Not a boost the tank would finish inside its minimum run, which would then heat on
            # past the target for the rest of it. A tank below the safety minimum is heated anyway,
            # and so is one the scheduled window finds short of its set hour's target.
            needed = (
                self.dhw_optimizer.estimate_heating_time(current_dhw_temp, decision.target_temp)
                * 60
            )
            if needed < DHW_MIN_RUN_MINUTES and not (decision.for_safety or decision.for_schedule):
                _LOGGER.debug(
                    "DHW control: %s needs %.0f min of heating, under the %d-min minimum run - "
                    "not starting",
                    decision.priority_reason,
                    needed,
                    DHW_MIN_RUN_MINUTES,
                )
                return

            # Turn ON temporary lux to boost DHW
            _LOGGER.info(
                "DHW control: Activating temporary lux - %s (DHW: %.1f°C, DM: %.0f)",
                decision.priority_reason,
                current_dhw_temp,
                thermal_debt,
            )
            # Through the one door, which is what records that this boost is ours - and therefore
            # what lets the unload cleanup find it again. See _set_temporary_lux.
            if await self._set_temporary_lux(True):
                self._last_dhw_control_time = now_time
                self._lux_boost_started_at = now_time

        elif not decision.should_heat and is_lux_on and in_minimum_run and not decision.for_safety:
            _LOGGER.debug(
                "DHW control: %s - keeping the boost to its %d-min minimum run",
                decision.priority_reason,
                DHW_MIN_RUN_MINUTES,
            )
        elif not decision.should_heat and is_lux_on:
            # Turn OFF temporary lux to block/stop DHW
            _LOGGER.info(
                "DHW control: Deactivating temporary lux - %s (DHW: %.1f°C, DM: %.0f)",
                decision.priority_reason,
                current_dhw_temp,
                thermal_debt,
            )
            await self._set_temporary_lux(False)
        else:
            # No change needed
            _LOGGER.debug(
                "DHW control: No change needed (should_heat=%s, lux_on=%s, reason=%s)",
                decision.should_heat,
                is_lux_on,
                decision.priority_reason,
            )

    def _accumulate_spot_savings(self, nibe_data, price_data) -> None:
        """Accumulate the same-energy price reference from measured scheduled observations.

        This is a cost comparison, not money saved by EffektGuard. Keep the measurement guard:
        the adapter's temperature-based power estimate cannot become a monetary observation.
        """
        if (
            not price_data
            or not getattr(price_data, "today", None)
            or not nibe_data
            or nibe_data.power_kw is None
            or nibe_data.power_is_estimated
        ):
            return

        current_quarter = price_data.get_period_index(dt_util.now())
        if current_quarter is None:
            return

        prices_today = [quarter.price for quarter in price_data.today]
        average_price = sum(prices_today) / len(prices_today)
        current_price = price_data.today[current_quarter].price

        self.savings_calculator.price_unit = getattr(self.gespot, "price_unit", None)
        cycle_savings = self.savings_calculator.calculate_spot_savings_per_cycle(
            actual_power_kw=nibe_data.power_kw,
            current_price=current_price,
            average_price_today=average_price,
            cycle_minutes=UPDATE_INTERVAL_MINUTES,
        )

        if (
            self.savings_calculator.is_sek_price_unit
            and self.savings_calculator.price_to_main_unit_factor() is not None
        ):
            self._daily_spot_savings += cycle_savings
            self._daily_spot_comparison_observed = True
        else:
            _LOGGER.debug(
                "Skipping price-comparison aggregation for unsupported monetary unit %s",
                self.savings_calculator.price_unit,
            )

    def _price_comparison_to_dict(self) -> dict[str, object]:
        """The price-timing comparison, for storage across restarts: its completed days, and the
        day in progress with the local date it belongs to. Amounts are SEK. The OFF-period peak
        (kW) is stored with it."""
        return {
            **self.savings_calculator.to_dict(),
            "day": self._last_update_date.isoformat(),
            "day_sek": self._daily_spot_savings,
            "day_observed": self._daily_spot_comparison_observed,
        }

    def _restore_price_comparison(self, saved: dict) -> None:
        """Take up the price-timing comparison where a previous run left it.

        The day that was in progress goes on while it is still today. Once it has ended it is
        counted as it stood, as the day change counts any observed day, whole or not. A block that
        does not read as one is left out whole: the comparison starts again, and nothing else is
        lost with it. The OFF-period peak stored with it is read first, and on its own.
        """
        self.savings_calculator.restore_off_period_peak(saved)
        try:
            day = date.fromisoformat(saved["day"])
            day_sek = float(saved["day_sek"])
            observed = saved["day_observed"]
        except (KeyError, TypeError, ValueError, OverflowError):
            day = None
        if (
            day is None
            or day > self._last_update_date
            or not isinstance(observed, bool)
            or not self.savings_calculator.restore(
                saved, day_sek if observed else None, ended=day < self._last_update_date
            )
        ):
            _LOGGER.warning("The stored price-timing comparison cannot be read - it starts again")
            return
        if observed and day == self._last_update_date:
            self._daily_spot_savings = day_sek
            self._daily_spot_comparison_observed = True

    def _cost_comparisons(self) -> SavingsEstimate:
        """The price-timing projection and the OFF-period peak comparison the sensor shows."""
        return self.savings_calculator.estimate_monthly_savings(
            current_peak_kw=self.peak_this_month,
            baseline_peak_kw=self.savings_calculator.baseline_monthly_peak,
            average_spot_savings_per_day=self.savings_calculator.average_daily_spot_savings,
        )

    async def async_reset_price_comparison(self) -> None:
        """Start the price-timing comparison again: no completed days, and today from now.

        Under the control lock, so no cycle is adding to the day or saving while it is cleared.
        Saved at once, and shown at once: the sensor does not wait for the pump to be read.
        """
        async with self._control_lock:
            self.savings_calculator.reset_price_comparison()
            self._daily_spot_savings = 0.0
            self._daily_spot_comparison_observed = False
            await self._save_learned_data(
                self.adaptive_learning, self.thermal_predictor, self.weather_learner
            )
            if self.data:
                self.data["savings"] = self._cost_comparisons()
        self.async_update_listeners()

    async def _update_peak_tracking(self, nibe_data) -> None:
        """Read this cycle's power for the effect layer, then book the day's and month's peaks.

        Runs before the decision. Only a measurement - the meter or the pump's phase currents -
        reaches the monthly peaks; an estimate is shown, never recorded.
        """
        # A read that fails below must not leave the last cycle's value standing as this one's.
        self.current_power_kw = None
        try:
            # Check if we have external power sensor (whole house)
            has_external_power_sensor = hasattr(self.nibe, "_power_sensor_entity") and bool(
                self.nibe.power_sensor_entity
            )

            # Where this cycle's power reading came from. The billing guard at the end asks THIS,
            # and nothing else: keying on whether a power entity is configured says nothing about
            # whether it answered, and let a dropped-out meter's estimate be billed as a meter peak.
            power_source = POWER_SOURCE_NONE

            # PRIORITY 1: External power meter (whole house including NIBE)
            # This is MOST IMPORTANT for peak billing - measures total house consumption
            # Used for: Monthly peak tracking (effect tariff billing)
            current_power = None
            if has_external_power_sensor:
                power_entity_id = self.nibe.power_sensor_entity
                power_state = self.hass.states.get(power_entity_id)

                # Unit handling lives in one place, shared with the NIBE adapter, which reads the
                # same entity: an unrecognised or absent unit is refused rather than guessed.
                current_power = power_kw_from_state(power_state)

                if current_power is not None:
                    power_source = POWER_SOURCE_EXTERNAL_METER
                    _LOGGER.debug(
                        "📊 External power meter (whole house): %.3f kW from %s",
                        current_power,
                        power_entity_id,
                    )
                    # Mark sensor as available (in case event listener hasn't fired yet)
                    if not self._power_sensor_available:
                        self._power_sensor_available = True
                        _LOGGER.debug("External power sensor marked as available")
                    if self._power_meter_silent:
                        _LOGGER.info(
                            "External power meter %s is reporting again (%.3f kW)",
                            power_entity_id,
                            current_power,
                        )
                        self._power_meter_silent = False
                elif not self._power_sensor_available:
                    # Never seen alive - wait for the listener rather than tracking peaks on nothing
                    _LOGGER.debug(
                        "External power sensor %s not yet available (state: %s) - "
                        "skipping peak tracking (listener active: %s)",
                        power_entity_id,
                        power_state.state if power_state else "None",
                        self._power_sensor_listener is not None,
                    )
                    return  # Exit early, event listener will trigger refresh when ready
                else:
                    # It has answered before and is not answering now. Everything below still runs -
                    # the day's peak still shows a figure - but the source is not a measurement, so
                    # nothing invented here reaches the tariff record or peak protection, and an
                    # outage longer than MAX_BILLING_OBSERVATION_GAP_MINUTES refuses the whole
                    # period rather than billing a stale reading stretched across it. Reported when
                    # the outage begins and when it ends, not on every cycle it lasts.
                    (_LOGGER.debug if self._power_meter_silent else _LOGGER.warning)(
                        "External power meter %s is not reporting (state %s). This cycle is not "
                        "billable, and an outage longer than %d minutes refuses the whole billing "
                        "period rather than billing a stale reading.",
                        power_entity_id,
                        power_state.state if power_state else "None",
                        MAX_BILLING_OBSERVATION_GAP_MINUTES,
                    )
                    self._power_meter_silent = True

            # PRIORITY 2: NIBE phase currents (NIBE heat pump only - for reference/debugging)
            # Calculates real NIBE power from BE1/BE2/BE3 current sensors
            # Used when: No external meter available
            # Note: Only measures NIBE, not whole house (less useful for peak billing)
            if current_power is None and nibe_data.phase1_current is not None:
                current_power = self.nibe.calculate_power_from_currents(
                    nibe_data.phase1_current,
                    nibe_data.phase2_current,
                    nibe_data.phase3_current,
                )
                if current_power is not None:
                    power_source = POWER_SOURCE_NIBE_CURRENTS
                    _LOGGER.debug(
                        "⚡ NIBE power from phase currents: %.3f kW "
                        "(L1=%.1fA, L2=%.1fA, L3=%.1fA)",
                        current_power,
                        nibe_data.phase1_current,
                        nibe_data.phase2_current or 0.0,
                        nibe_data.phase3_current or 0.0,
                    )

            # PRIORITY 3: Estimate from compressor Hz (NOT FOR PEAK TRACKING!)
            # Only used for display/debugging when no real measurements available
            # WARNING: Never record estimated peaks - billing must use real measurements only
            if current_power is None and nibe_data.compressor_hz:
                current_power = self.effect.estimate_power_from_compressor(
                    nibe_data.compressor_hz, nibe_data.outdoor_temp
                )
                power_source = POWER_SOURCE_ESTIMATE
                _LOGGER.debug(
                    "⚙️  Power estimated from compressor: %.2f kW (%d Hz, %.1f°C outdoor) "
                    "[ESTIMATE ONLY - not used for peak billing]",
                    current_power,
                    nibe_data.compressor_hz,
                    nibe_data.outdoor_temp,
                )

            # PRIORITY 4: Last resort estimation (NOT FOR PEAK TRACKING!)
            # Only for display when nothing else available
            # WARNING: Never record estimated peaks
            if current_power is None:
                is_heating = getattr(nibe_data, "is_heating", False)
                outdoor_temp = getattr(nibe_data, "outdoor_temp", 0.0)
                current_power = self.effect.estimate_power_consumption(is_heating, outdoor_temp)
                power_source = POWER_SOURCE_ESTIMATE
                # Reported once: on an install with no meter it is every cycle the compressor stands
                # still, and a meter outage has already been reported above. A real measurement
                # (the meter, or the pump's phase currents) re-arms it.
                quiet = self._power_meter_silent or self._power_fallback_reported
                (_LOGGER.debug if quiet else _LOGGER.warning)(
                    "⚠️  Power estimation fallback: %.2f kW (no real data available) "
                    "[ESTIMATE ONLY - not used for peak billing]",
                    current_power,
                )
                self._power_fallback_reported = True
            elif power_source in (POWER_SOURCE_EXTERNAL_METER, POWER_SOURCE_NIBE_CURRENTS):
                self._power_fallback_reported = False

            # Do NOT override a low meter reading with a compressor-draw estimate on the assumption
            # that solar is masking grid import. The grid bills grid IMPORT, which is exactly what
            # the meter saw: if solar covers 4.7 kW of a 5.0 kW compressor, 0.3 kW was imported and
            # 0.3 kW is charged. Substituting ~5.5 kW inflated the month's peak tenfold, and the
            # effect tariff bills the top three quarters, so it would stand for weeks.

            # Publish the instantaneous reading for the effect layer (see the decision site for why
            # it must be current power and never peak_today). This runs before the decision. Only a
            # measurement: an estimate never reaches the peaks it would be compared against
            # (PEAK_CONTROL_POWER_SOURCES), and it does not drive peak protection either. Published,
            # a meter that dropped out mid-month had the compressor-Hz estimate (5.5 kW at 90 Hz)
            # cut the curve to -3 at weight 1.0 against the meter's own peaks.
            self.current_power_kw = (
                current_power if power_source in PEAK_CONTROL_POWER_SOURCES else None
            )

            # The source is recorded where the value was produced, never reconstructed here from the
            # config entry and the number's magnitude - which once filed a compressor estimate as
            # "external_meter", making an invented peak look measured.
            measurement_source = power_source

            # Get current timestamp for peak tracking
            now = dt_util.now()

            # Update daily peak (always track for display, even if estimated)
            if current_power > self.peak_today:
                self.peak_today = current_power
                self.peak_today_time = now
                self.peak_today_source = measurement_source
                self.peak_today_period = get_current_billing_period(now)

                _LOGGER.info(
                    "New daily peak: %.2f kW at %s (source: %s)",
                    current_power,
                    now.strftime("%H:%M:%S"),
                    measurement_source,
                )

            # Only record monthly peaks from REAL measurements: billing must be accurate. This asks
            # where THIS cycle's number came from, not whether a power entity is configured - a
            # meter that has gone unavailable still satisfies the latter, so the estimate that
            # replaced it would be billed in the very cycle the log says it must not.
            if power_source not in PEAK_CONTROL_POWER_SOURCES:
                _LOGGER.debug(
                    "Skipping monthly peak recording: %.2f kW came from %s, which is not a "
                    "measurement. Peak protection must not be driven by a guess.",
                    current_power,
                    power_source,
                )
                return

            # The billed quantity - the time-weighted mean over a billing period - is defined once, in
            # billing_period.py, so the coordinator and the simulator cannot diverge. Two copies
            # once did, both wrong on the DST fall-back, and merged the repeated hour into one,
            # deleting a 9 kW billing peak.
            completed = self._billing_period.add(now, current_power, power_source)

            peak_event = None
            # This month's peaks only. A month's last quarter closes at the first reading of the
            # next, after the rollover in _read_and_decide has pruned the old month: recorded then,
            # October's 23:45 quarter became November's highest peak until the next restart.
            if completed is not None and in_billing_month(completed.started_at):
                peak_event = await self.effect.record_period_measurement(
                    power_kw=completed.mean_power_kw,
                    period=completed.billing_period,
                    timestamp=completed.started_at,
                    # The period's OWN provenance - every sample votes, not the closing cycle.
                    source=completed.source,
                )

            if (
                peak_event
                and not self.entry.data.get("enable_optimization", True)
                and peak_event.is_billable
            ):
                # Historical OFF-period peak reference only: a real, tariff-weighted whole-house
                # reading. Weather, comfort, other loads and stored heat differ across periods;
                # this is not a counterfactual bill or savings attributed to EffektGuard.
                self.savings_calculator.update_baseline_peak(peak_event.effective_power)

            if peak_event:
                _LOGGER.info("New monthly peak: %.2f kW", self.peak_this_month)

        except (AttributeError, KeyError, ValueError, TypeError) as err:
            _LOGGER.warning("Failed to update peak tracking: %s", err)

    async def _write_curve_offset(self, offset: float, *, force_write: bool = False) -> int | None:
        """The ONE way this integration reaches the heat pump. Return the applied integer.

        A coordinator that has been shut down is not a writer. `_do_aligned_refresh` runs on
        `hass.async_create_task`, so HA cannot cancel it on unload and it stays mid-flight for
        seconds awaiting the weather forecast; without this check it would drive the pump after
        unload, leaving the reload's new coordinator a second writer.

        tests/unit/coordinator/test_an_unloaded_integration_does_not_drive_the_heat_pump.py
        """
        if self._shutdown_requested:
            _LOGGER.debug(
                "Coordinator is shut down - refusing to write offset %.2f°C to the pump. The entry "
                "is unloaded; an in-flight refresh does not get the last word.",
                offset,
            )
            return None

        return await self.nibe.set_curve_offset(offset, force_write=force_write)

    async def _write_enhanced_ventilation(
        self, enabled: bool, *, force_write: bool = False
    ) -> bool:
        """The ONE way this integration commands the exhaust fan. Returns whether it wrote.

        Same race as the curve offset: written from the control loop, so it rides the same in-flight
        refresh. Worse on a reload - the dead coordinator can switch the fan ON while the new one
        starts up believing it is off, and nothing is left that will ever turn it off again.
        """
        if self._shutdown_requested:
            _LOGGER.debug(
                "Coordinator is shut down - refusing to set enhanced ventilation to %s. The entry "
                "is unloaded; the fan is not its to command.",
                enabled,
            )
            return False

        # Before the write: the switch can change again while the pump answers
        self._own_fan_boost = enabled
        if enabled:
            self._watch_the_fan()
        written = await self.nibe.set_enhanced_ventilation(enabled, force_write=force_write)
        if enabled and not written:
            self._own_fan_boost = False
        return written

    def _watch_the_fan(self) -> None:
        """Watch the fan switch between control cycles, as setup_lux_listener does the lux switch.

        Off and on again in between, a boost of the household's own is not taken for EffektGuard's.
        """
        if self._fan_listener is not None:
            return

        @callback
        def _fan_changed(event) -> None:
            state = event.data["new_state"]
            if state is None or state.state != STATE_ON:
                self._own_fan_boost = False

        self._fan_listener = async_track_state_change_event(
            self.hass, [self.nibe.entity_cache["increased_ventilation"]], _fan_changed
        )

    async def async_set_offset(self, offset: float, *, force_write: bool = False) -> int | None:
        """Apply heating curve offset to NIBE system.

        Args:
            offset: Offset value in °C (-10 to +10)
            force_write: Bypass ordinary write suppression for a safety transition.

        Returns:
            Integer applied to NIBE, or None when no write reached the pump.
        """
        try:
            applied_offset = await self._write_curve_offset(offset, force_write=force_write)
            if applied_offset is None:
                return None
            self.current_offset = float(applied_offset)
            self.last_applied_offset = float(applied_offset)
            self.last_offset_timestamp = dt_util.utcnow()
            self._learned_data_changed = True  # Trigger save on shutdown
            _LOGGER.info("Applied offset: %d°C", applied_offset)
            return applied_offset
        except (HomeAssistantError, AttributeError, OSError, ValueError) as err:
            _LOGGER.error("Failed to apply offset: %s", err)
            raise

    async def set_optimization_enabled(self, enabled: bool) -> None:
        """Enable or disable optimization.

        Args:
            enabled: True to enable optimization, False to disable
        """
        if self._shutdown_requested:
            _LOGGER.debug("Coordinator is shut down - ignoring optimization mode change")
            return

        if enabled:
            _LOGGER.info("Optimization enabled")
            previous_data = dict(self.entry.data)
            enabled_data = dict(previous_data)
            enabled_data[CONF_ENABLE_OPTIMIZATION] = True
            self.hass.config_entries.async_update_entry(self.entry, data=enabled_data)
            try:
                # Resume normal optimization now rather than waiting for the next aligned tick.
                await self.async_refresh_and_apply()
            except Exception:
                self.hass.config_entries.async_update_entry(self.entry, data=previous_data)
                raise
        else:
            _LOGGER.info("Optimization disabled - resetting offset to neutral")
            async with self._control_lock:
                not_neutral = await self._put_the_pump_back_on_its_curve()
            if not_neutral:
                # OFF must not be displayed until every owned actuator is KNOWN neutral.
                raise HomeAssistantError(not_neutral)

            disabled_data = dict(self.entry.data)
            disabled_data[CONF_ENABLE_OPTIMIZATION] = False
            self.hass.config_entries.async_update_entry(self.entry, data=disabled_data)

    async def _put_the_pump_back_on_its_curve(self) -> str | None:
        """Offset 0, our hot-water boost cancelled, the fan back to normal. Caller holds the lock.

        Returns what could not be confirmed neutral, or None. Shared by OFF and by unloading the
        integration, so turning it off and disabling or removing it leave the pump the same way.
        """
        applied_offset = await self.async_set_offset(0.0, force_write=True)
        await self._cancel_our_dhw_boost()
        is_enhanced = await self.nibe.is_enhanced_ventilation_active()
        if is_enhanced is None and self.nibe.has_ventilation_control:
            # The fan may be enhanced and the switch cannot say.
            return (
                "Cannot confirm the NIBE ventilation is back to normal - "
                "the ventilation switch is unavailable"
            )
        if is_enhanced:
            if not await self._write_enhanced_ventilation(False, force_write=True):
                return "Could not return NIBE ventilation to its normal setting"
            self._airflow_enhance_start = None
            self._airflow_normal_since = dt_util.utcnow()
        if applied_offset != 0:
            return "Could not reset the NIBE heating offset to neutral"
        return None

    async def async_hand_the_pump_back(self) -> None:
        """On unload - disable, remove or a full reload - leave the pump on its normal curve.

        Without this, unloading left the offset wherever the last cycle put it, -10 in a peak
        quarter, and nothing was left to bring it back (hacs/default#12414). OFF already returns
        the pump to its curve, so there is nothing to hand back then. Runs under the control lock
        and before async_shutdown: an in-flight cycle either writes first and is overwritten, or
        waits and is refused once the shutdown has set its flag. A failure does not block the
        unload; the user is told to check the offset.
        """
        if self._shutdown_requested or not self.optimization_enabled:
            return
        async with self._control_lock:
            try:
                not_neutral = await self._put_the_pump_back_on_its_curve()
            except (HomeAssistantError, AttributeError, OSError, ValueError) as err:
                not_neutral = str(err)
        if not_neutral:
            _LOGGER.warning(
                "EffektGuard is unloading but could not leave the pump on its normal curve: %s. "
                "Check the heating offset on the pump.",
                not_neutral,
            )
        else:
            _LOGGER.info("Unloading: the pump is back on its normal curve (offset 0)")

    async def async_start_dhw_boost(self, duration_minutes: int, now_time: datetime) -> None:
        """Start a user-commanded hot-water boost that price optimization may not cancel.

        Only safety outranks the user: `hot_water_unsafe_reason` refuses the boost here, on the
        pump as it reads now, and stops it on any later cycle (_end_user_dhw_boost_when_due); so
        does unload. A pump that cannot be read refuses it too. The duration is real - EffektGuard turns the switch back off when it expires,
        through the same owned door the cleanup uses - so the service argument means what it
        says instead of being validated and discarded. NIBE's own lux timeout still applies
        underneath; whichever ends first wins.

        Under the control lock, as OFF and the control cycle are: switched OFF while the switch call
        was in flight, the boost used to start after OFF's cleanup had found nothing to cancel, and
        ran on while EffektGuard was OFF.
        """
        async with self._control_lock:
            if not self.optimization_enabled:
                raise HomeAssistantError(
                    "EffektGuard is OFF. Turn optimization on before boosting hot water."
                )

            # Refused by the rule that would stop it on the next cycle, or it is a five-minute
            # pulse - judged on a reading taken now. The last cycle's is up to a cycle old, and
            # hours old once reads have failed: a house at 17 C and -2000 DM started a boost on
            # the safe reading before it. A pump that cannot be read cannot supervise one either.
            try:
                nibe = await self.nibe.get_current_state()
            except (UpdateFailed, AttributeError, KeyError, ValueError, TypeError) as err:
                raise HomeAssistantError(
                    f"Hot water boost refused: the heat pump cannot be read ({err})"
                ) from err
            unsafe = self.dhw_optimizer.hot_water_unsafe_reason(
                nibe.degree_minutes, nibe.indoor_temp
            )
            if unsafe:
                raise HomeAssistantError(f"Hot water boost refused for safety: {unsafe}")

            if not await self._set_temporary_lux(True):
                raise HomeAssistantError(
                    f"Could not start the hot-water boost on {self.temp_lux_entity}"
                )
            self._service_boost_until = now_time + timedelta(minutes=duration_minutes)
            self._last_dhw_control_time = now_time

    async def async_apply_manual_override(self, offset: float, duration_minutes: int) -> None:
        """Apply one explicit user heating command through the locked control path."""
        if not self.entry.data.get("enable_optimization", True):
            raise HomeAssistantError(
                "EffektGuard is OFF. Turn optimization on before commanding a heating offset."
            )

        self.engine.set_manual_override(offset, duration_minutes)
        try:
            await self.async_refresh_and_apply(explicit_command=True)
        except Exception:
            self.engine.clear_manual_override()
            raise

    @property
    def held_target(self) -> float:
        """The indoor temperature being held, AWAY setback included."""
        return held_target_of({**self.entry.data, **self.entry.options})

    async def async_update_config(self, options: "EffektGuardConfigDict") -> None:
        """Update configuration without full reload.

        Allows hot-reload of runtime options like target temperature,
        thermal mass, and DHW settings without restarting the integration.

        Args:
            options: Dictionary of updated option values
        """
        _LOGGER.debug("Updating configuration: %s", options)

        # Update decision engine cached configuration values
        # CRITICAL: Decision engine caches these at init, must update them here
        if CONF_TARGET_INDOOR_TEMP in options or CONF_AWAY in options:
            self.engine.target_temp = held_target_of(options)
            _LOGGER.debug("Updated target temperature: %.1f°C", self.engine.target_temp)

        if "tolerance" in options:
            self.engine.tolerance = float(options["tolerance"])
            # The constant, not a second copy of 0.4. A number that lives in two places is a
            # number that will eventually disagree with itself.
            self.engine.tolerance_range = self.engine.tolerance * TOLERANCE_RANGE_MULTIPLIER
            _LOGGER.debug(
                "Updated tolerance: %.1f (range: %.1f°C)",
                self.engine.tolerance,
                self.engine.tolerance_range,
            )

        # Update thermal model parameters: the thermal mass with all the engine derives from it
        if "thermal_mass" in options:
            self.engine.set_thermal_mass(options["thermal_mass"])
            _LOGGER.debug("Updated thermal mass: %.2f", options["thermal_mass"])

        if "insulation_quality" in options:
            self.engine.thermal.insulation_quality = options["insulation_quality"]
            _LOGGER.debug("Updated insulation quality: %.2f", options["insulation_quality"])

        # Update optimization mode and recalculate mode config
        if "optimization_mode" in options:
            self.engine.config["optimization_mode"] = options["optimization_mode"]
            self.engine.update_mode_config()  # Recalculate mode-specific settings
            _LOGGER.debug("Updated optimization mode: %s", options["optimization_mode"])

        # Update control priority (note: stored in config dict, not cached)
        if "control_priority" in options:
            self.engine.config["control_priority"] = options["control_priority"]
            _LOGGER.debug("Updated control priority: %s", options["control_priority"])

        # Update switch states (stored in config dict, checked by layers)
        switch_keys = {
            "enable_optimization",
            "enable_peak_protection",
            "enable_price_optimization",
            "enable_weather_prediction",
            "enable_hot_water_optimization",
        }
        for key in switch_keys:
            if key in options:
                self.engine.config[key] = options[key]
                _LOGGER.debug("Updated switch %s: %s", key, options[key])

        # Update peak protection margin (note: stored in config dict, not cached)
        if "peak_protection_margin" in options:
            self.engine.config["peak_protection_margin"] = options["peak_protection_margin"]
            _LOGGER.debug("Updated peak protection margin: %.2f", options["peak_protection_margin"])

        # Update DHW settings
        dhw_config_changed = False
        dhw_keys = {
            "dhw_morning_hour",
            "dhw_morning_enabled",
            "dhw_evening_hour",
            "dhw_evening_enabled",
            "dhw_target_temp",
            CONF_DHW_MIN_AMOUNT,  # Include min_amount to trigger rebuild when changed
        }

        if any(key in options for key in dhw_keys):
            dhw_config_changed = True

        if dhw_config_changed:
            # Rebuild DHW demand periods
            dhw_target = float(options.get("dhw_target_temp", DEFAULT_DHW_TARGET_TEMP))
            # Get user-configured minimum hot water amount (default 5 minutes)
            dhw_min_amount = int(options.get(CONF_DHW_MIN_AMOUNT, DHW_MIN_AMOUNT_DEFAULT))
            demand_periods = []

            if options.get("dhw_morning_enabled", True):
                morning_hour = int(options.get("dhw_morning_hour", DEFAULT_DHW_MORNING_HOUR))
                demand_periods.append(
                    DHWDemandPeriod(
                        availability_hour=morning_hour,
                        target_temp=dhw_target,
                        duration_hours=2,
                        min_amount_minutes=dhw_min_amount,  # Apply user's configured min amount
                    )
                )

            if options.get("dhw_evening_enabled", True):
                evening_hour = int(options.get("dhw_evening_hour", DEFAULT_DHW_EVENING_HOUR))
                demand_periods.append(
                    DHWDemandPeriod(
                        availability_hour=evening_hour,
                        target_temp=dhw_target,
                        duration_hours=3,
                        min_amount_minutes=dhw_min_amount,  # Apply user's configured min amount
                    )
                )

            self.dhw_optimizer.demand_periods = demand_periods
            # Update user_target_temp to match the new configuration
            self.dhw_optimizer.user_target_temp = dhw_target
            _LOGGER.debug(
                "Updated DHW demand periods: %d periods (target: %.1f°C)",
                len(demand_periods),
                dhw_target,
            )

        # Handle airflow optimization toggle (F750/F730 exhaust air heat pumps)
        # Note: Optimizer is always created, this just controls whether it applies changes
        if CONF_ENABLE_AIRFLOW_OPTIMIZATION in options:
            airflow_enabled = options[CONF_ENABLE_AIRFLOW_OPTIMIZATION]
            _LOGGER.debug("Updated airflow optimization: %s", airflow_enabled)

            # If disabling, turn off enhanced ventilation if active. This runs on every setting
            # change, so not once the fan is left to the household.
            if airflow_enabled:
                self._fan_left_alone = False
            else:
                self._airflow_enhance_start = None
                try:
                    if (
                        not self._fan_left_alone
                        and await self.nibe.is_enhanced_ventilation_active()
                    ):
                        # Its own boost ends inside the pause between two writes too
                        await self._write_enhanced_ventilation(
                            False, force_write=self._own_fan_boost
                        )
                        _LOGGER.info("Disabled enhanced ventilation on airflow optimizer disable")
                    # As they are now: either can have changed while the pump answered
                    if (
                        not self.entry.data.get(CONF_ENABLE_AIRFLOW_OPTIMIZATION, False)
                        and await self.nibe.is_enhanced_ventilation_active() is False
                    ):
                        self._fan_left_alone = True
                except (AttributeError, ValueError, OSError) as err:
                    _LOGGER.warning("Failed to disable enhanced ventilation: %s", err)

        # Update airflow rates if changed
        if self.airflow_optimizer:
            if CONF_AIRFLOW_STANDARD_RATE in options:
                self.airflow_optimizer.flow_standard = float(options[CONF_AIRFLOW_STANDARD_RATE])
                _LOGGER.debug(
                    "Updated airflow standard rate: %.0f m³/h", options[CONF_AIRFLOW_STANDARD_RATE]
                )
            if CONF_AIRFLOW_ENHANCED_RATE in options:
                self.airflow_optimizer.flow_enhanced = float(options[CONF_AIRFLOW_ENHANCED_RATE])
                _LOGGER.debug(
                    "Updated airflow enhanced rate: %.0f m³/h", options[CONF_AIRFLOW_ENHANCED_RATE]
                )

        # Configuration is now updated in the engine's internal state
        # Next coordinator update cycle (≤5 min) will use these new values
        # No need for immediate refresh - that causes UI flicker and sensor unavailability

        _LOGGER.info("Configuration updated without reload - changes apply on next cycle")

    @property
    def peak_this_month(self) -> float:
        """The month's highest peak, as the EffectManager holds it - the record, not a copy.

        The HIGHEST of the tracked peaks: `record_period_measurement` returns an event for any new
        entry while the top three fill, so a 6.0 kW peak followed by a 2.0 kW period is still 6.0.
        A copy kept here drifted from the record: `reset_peak_tracking` cleared the store and left
        the old peak shown and defended, and the sensor restored last month's peak into it after a
        restart in a new month.
        """
        return self.effect.get_monthly_peak_summary()["highest"]

    @property
    def current_peak(self) -> float:
        """Return current monthly peak power consumption.

        Returns:
            Monthly peak power in kW
        """
        return self.peak_this_month

    @property
    def optimization_enabled(self) -> bool:
        """Whether the master control gate permits explicit and automatic writes."""
        return self.entry.data.get(CONF_ENABLE_OPTIMIZATION, True)

    @property
    def model_profile(self):
        """Get heat pump model profile.

        Returns:
            Heat pump model profile instance
        """
        return self.heat_pump_model

    async def _record_learning_observations(
        self,
        nibe_data,
        weather_data,
        current_offset: float,
        *,
        register_read: float | None = None,
    ) -> None:
        """Record observations for all learning modules.

        Args:
            nibe_data: Current NIBE state
            weather_data: Weather forecast data
            current_offset: Current heating curve offset
            register_read: The offset register as the pump reported it this cycle, before any
                write. None leaves the hour unfollowed.
        """
        try:
            now = dt_util.utcnow()

            # Learning observes on its own clock (LEARNING_OBSERVATION_INTERVAL_MINUTES), not the
            # control loop's: per-cycle indoor readings capture sensor quantisation, not the
            # building's hours-long time constant. The thermal PREDICTOR below still wants every
            # cycle - it tracks short-term trend, where five-minute resolution is the point (F-132).
            # An observation is dated, and its hour counted, in the cycles that read the pump:
            # counted from the end of a cycle an hour came out 60 or 65 minutes, where the room
            # forecast takes each one for an hour.
            read_at = nibe_data.timestamp
            last = self._last_learning_observation
            due = (
                last is None
                # Dated after now by a clock that ran ahead: it must not keep the present out.
                or last.timestamp() > now.timestamp()
                or control_cycle(read_at) - control_cycle(last)
                >= LEARNING_OBSERVATION_INTERVAL_MINUTES // UPDATE_INTERVAL_MINUTES
            )
            # The register on every cycle, read and then held: an observation carries the mean of
            # what the pump held over the hour it ends, not the one reading at its end.
            if register_read is not None:
                self.adaptive_learning.track_applied_offset(read_at, register_read, current_offset)
            # Without a room sensor the indoor reading is the adapter's placeholder, not the room:
            # learning observes only a measured room, and the predictor is told which one it got.
            room_measured = getattr(nibe_data, "indoor_temp_valid", True)
            if room_measured and due:
                self.adaptive_learning.record_observation(
                    timestamp=read_at,
                    indoor_temp=nibe_data.indoor_temp,
                    outdoor_temp=nibe_data.outdoor_temp,
                    heating_offset=current_offset,
                )
                self._last_learning_observation = read_at

            # Record thermal state for predictor, at the time the pump was read: the predictor counts
            # its history in the cycles that read the pump, and a cycle can end after the next one
            # was due.
            self.thermal_predictor.record_state(
                timestamp=nibe_data.timestamp,
                indoor_temp=nibe_data.indoor_temp,
                outdoor_temp=nibe_data.outdoor_temp,
                heating_offset=current_offset,
                flow_temp=nibe_data.flow_temp,
                degree_minutes=nibe_data.degree_minutes,
                indoor_measured=room_measured,
            )

            # Save thermal predictor state immediately (throttled to UPDATE_INTERVAL_MINUTES)
            # This ensures temperature trends persist across reboots
            await self._save_thermal_predictor_immediate()

            # Record weather pattern once per day (at midnight or first update of day)
            if weather_data and weather_data.forecast_hours:
                current_date = now.date()

                if self._last_weather_record_date != current_date:
                    # Extract daily temperature pattern from forecast
                    daily_temps = [hour.temperature for hour in weather_data.forecast_hours[:24]]

                    if daily_temps:
                        self.weather_learner.record_weather_pattern(
                            date=now,
                            daily_temps=daily_temps,
                        )
                        self._last_weather_record_date = current_date
                        _LOGGER.debug("Recorded weather pattern for %s", current_date)

            # Mark that learning data has changed
            self._learned_data_changed = True

            _LOGGER.debug("Recorded learning observations successfully")

        except (AttributeError, KeyError, ValueError, TypeError) as err:
            _LOGGER.warning("Failed to record learning observations: %s", err)
            # Don't raise - learning is optional, don't break optimization

    @_one_at_a_time
    async def _save_learned_data(
        self,
        adaptive_learning=None,
        thermal_predictor=None,
        weather_learner=None,
    ) -> None:
        """Persist learned parameters to storage.

        Args:
            adaptive_learning: AdaptiveThermalModel instance
            thermal_predictor: ThermalStatePredictor instance
            weather_learner: WeatherPatternLearner instance
        """
        try:
            learned_data = {
                "version": LEARNING_STORAGE_VERSION,
                "last_updated": dt_util.utcnow().isoformat(),
            }

            # Save last applied offset to avoid redundant API calls on restart
            if self.last_applied_offset is not None:
                learned_data["last_offset"] = {
                    "value": self.last_applied_offset,
                    "timestamp": (
                        self.last_offset_timestamp.isoformat()
                        if self.last_offset_timestamp
                        else None
                    ),
                }

            # Save thermal model parameters
            if adaptive_learning:
                learned_data["thermal_model"] = adaptive_learning.to_dict()

            # Save thermal predictor state (full state_history for trend analysis)
            if thermal_predictor:
                learned_data["thermal_predictor"] = thermal_predictor.to_dict()

            # Save weather patterns
            if weather_learner:
                learned_data["weather_patterns"] = weather_learner.to_dict()
                summary = weather_learner.get_pattern_database_summary()
                learned_data["weather_summary"] = summary

            # Save DHW optimizer state (critical for Legionella safety, heating rate learning)
            if self.dhw_optimizer:
                dhw_state = self.dhw_optimizer.get_dhw_state_for_persistence()
                if dhw_state:
                    learned_data["dhw_state"] = dhw_state

            # Where the pump starts its immersion heater: a restart must not forget it
            learned_data["immersion_start"] = self.engine.immersion_start.to_dict()

            learned_data["price_comparison"] = self._price_comparison_to_dict()

            await self.learning_store.async_save(learned_data)
            _LOGGER.debug("Saved learned data to storage")

        except (OSError, ValueError, KeyError, AttributeError) as err:
            _LOGGER.error("Failed to save learned data: %s", err, exc_info=True)

    async def _load_learned_data(self) -> dict[str, object] | None:
        """Load persisted learning data from storage.

        Returns:
            Dictionary with learned data, or None if not available
        """
        try:
            data = await self.learning_store.async_load()

            if data:
                _LOGGER.info(
                    "Loaded learned data from storage (version %s, updated %s)",
                    data.get("version"),
                    data.get("last_updated"),
                )
                return data

            _LOGGER.debug("No learned data in storage yet")
            return None

        except (OSError, ValueError, KeyError) as err:
            _LOGGER.warning("Failed to load learned data: %s", err)
            return None

    @_one_at_a_time
    async def _save_thermal_predictor_immediate(self) -> None:
        """Save thermal predictor state immediately (throttled to avoid excessive disk writes).

        Called after each temperature trend update to persist state_history across reboots.
        Uses throttling to limit disk writes to UPDATE_INTERVAL_MINUTES
        (same as coordinator updates). The price-timing comparison changes on every cycle too,
        and goes with the same write.
        """
        now = dt_util.utcnow()

        # Throttle saves to UPDATE_INTERVAL_MINUTES to avoid excessive disk I/O
        if self._last_predictor_save is not None:
            time_since_last_save = (now - self._last_predictor_save).total_seconds()
            if time_since_last_save < self._predictor_save_interval.total_seconds():
                _LOGGER.debug(
                    "Skipping thermal predictor save - throttled (%.0fs since last save)",
                    time_since_last_save,
                )
                return

        try:
            # Load existing learning data to preserve other modules
            existing_data = await self.learning_store.async_load() or {}

            # Update the thermal predictor data, and the price-timing comparison with it
            if self.thermal_predictor:
                existing_data["thermal_predictor"] = self.thermal_predictor.to_dict()
                existing_data["price_comparison"] = self._price_comparison_to_dict()
                existing_data["last_updated"] = now.isoformat()
                existing_data["version"] = existing_data.get("version", LEARNING_STORAGE_VERSION)

                await self.learning_store.async_save(existing_data)
                self._last_predictor_save = now

                _LOGGER.debug(
                    "Saved thermal predictor state: %d snapshots, %.1f°C/h trend",
                    len(self.thermal_predictor.state_history),
                    self.thermal_predictor.get_current_trend().get("rate_per_hour", 0.0),
                )
            else:
                _LOGGER.debug("No thermal predictor to save")

        except (OSError, ValueError, KeyError, AttributeError) as err:
            _LOGGER.warning("Failed to save thermal predictor state: %s", err)
            # Don't raise - continue operation even if save fails

    @_one_at_a_time
    async def _save_dhw_state_immediate(self) -> None:
        """Save DHW optimizer state immediately (Legionella boost tracking).

        Called when Legionella boost is detected to persist across reboots.
        Critical for safety - ensures we don't lose track of last boost time.

        The whole state, as the hourly save writes it: a hand-built dict of the boost time alone
        replaced the stored learned heating rate, which a restart before the next hourly save lost.

        The price-timing comparison is written as it stands now. What was read here can be older
        than a save made while it was being read, and would put an older comparison back.
        """
        try:
            # Load existing learning data to preserve other modules
            existing_data = await self.learning_store.async_load() or {}

            # Update DHW state
            if self.dhw_optimizer and (
                self.dhw_optimizer.last_legionella_boost or self.dhw_optimizer.last_hygiene_fallback
            ):
                existing_data["dhw_state"] = self.dhw_optimizer.get_dhw_state_for_persistence()
                existing_data["price_comparison"] = self._price_comparison_to_dict()
                existing_data["last_updated"] = dt_util.utcnow().isoformat()
                existing_data["version"] = existing_data.get("version", LEARNING_STORAGE_VERSION)

                await self.learning_store.async_save(existing_data)

                _LOGGER.debug(
                    "Saved DHW state: last high-temperature cycle at %s, hygiene fallback at %s",
                    self.dhw_optimizer.last_legionella_boost,
                    self.dhw_optimizer.last_hygiene_fallback,
                )
            else:
                _LOGGER.debug("No DHW state to save")

        except (OSError, ValueError, KeyError, AttributeError) as err:
            _LOGGER.warning("Failed to save DHW state: %s", err)
            # Don't raise - continue operation even if save fails
