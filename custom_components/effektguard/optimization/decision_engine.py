"""Multi-layer decision engine for optimization.

Implements layered decision-making architecture that integrates:
- Safety constraints (temperature limits, thermal debt prevention)
- Effect tariff protection (15-minute peak avoidance)
- Weather prediction (pre-heating before cold)
- Mathematical weather compensation with adaptive climate zones
- Spot price optimization (cost reduction)
- Comfort maintenance (temperature tolerance)
- Emergency recovery (degree minutes critical threshold)

Each layer votes on offset, final decision is weighted aggregation.
Globally applicable with latitude-based climate zone detection.
Automatically adapts from Arctic (-30°C) to Mild (5°C) climates without configuration.
"""

import copy
import logging
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Final, Optional, TypedDict

from homeassistant.util import dt as dt_util

from ..const import (
    COMPRESSOR_SATURATION_BAND_HZ,
    CONF_MIN_TEMP_LIMIT,
    WEATHER_DAILY_MEAN_HOURS,
    WEATHER_FORECAST_PERIOD_HOURS,
    WEATHER_FORECAST_HORIZON,
    DEFAULT_HEAT_LOSS_COEFFICIENT,
    DEFAULT_TARGET_TEMP,
    DEFAULT_THERMAL_MASS,
    DEFAULT_TOLERANCE,
    DEFAULT_WEATHER_COMPENSATION_WEIGHT,
    DM_CRITICAL_PEAK_AWARE_OFFSETS,
    DM_PER_HOUR_PER_OFFSET_STEP,
    DM_RATE_WINDOW_MINUTES,
    DM_RECOVERY_TIERS,
    DM_THRESHOLD_IMMERSION_LIMIT,
    DM_TIER_EMERGENCY,
    THERMAL_MASS_CONCRETE_UFH_THRESHOLD,
    THERMAL_MASS_TIMBER_UFH_THRESHOLD,
    IMMERSION_GUARD_APPROACH_HOURS,
    IMMERSION_GUARD_ENGAGE_DM,
    IMMERSION_GUARD_FADE,
    IMMERSION_GUARD_HOLD_DM,
    IMMERSION_GUARD_MIN_SPAN_MINUTES,
    IMMERSION_GUARD_PAUSE_HOURS,
    LAYER_WEIGHT_SAFETY,
    MAX_OFFSET,
    MIN_OFFSET,
    MIN_TEMP_LIMIT,
    POWER_VALIDATION_MARGIN,
    SAFETY_EMERGENCY_OFFSET,
    WEAR_GUARD_COOLING_RATE,
    WEAR_GUARD_STEADY_ROOM_RATE,
    TOLERANCE_RANGE_MULTIPLIER,
    TREND_BOOST_OFFSET_LIMIT,
    TREND_DAMPING_COOLING_BOOST,
    TREND_DAMPING_NEUTRAL,
    TREND_DAMPING_WARMING,
    MODE_CONFIGS,
    OPTIMIZATION_MODE_BALANCED,
    OVERSHOOT_PROTECTION_DEEPEST,
    QuarterClassification,
    REASONING_SEPARATOR,
    WARM_WEATHER_COAST_BELOW_TARGET,
    WARM_WEATHER_COAST_FLOOR_MARGIN,
    WARM_WEATHER_COAST_SAFETY_MARGIN,
    WAIT_CHEAPER_ROOM_OVER,
    WAIT_CHEAPER_WARMING,
    WAIT_CHEAPER_WARMING_HOURS,
)
from ..utils.episode import Episode
from ..utils.immersion_start import ImmersionStart
from ..utils.reasons import adjusted
from ..utils.time_utils import seconds_between
from ..utils.volatile_helpers import get_volatile_info
from .climate_zones import ClimateZoneDetector
from .comfort_layer import ComfortLayer
from .prediction_layer import ThermalStatePredictor
from .thermal_layer import (
    EmergencyLayer,
    EmergencyLayerDecision,
    ProactiveLayer,
    is_cooling_rapidly,
    is_warming_rapidly,
)
from .weather_layer import (
    AdaptiveClimateSystem,
    WeatherCompensationCalculator,
    WeatherCompensationLayer,
    WeatherPredictionLayer,
    forecast_rise,
)

if TYPE_CHECKING:
    from ..models.types import EffektGuardConfigDict

_LOGGER = logging.getLogger(__name__)


def safety_floor_of(config: Mapping[str, Any]) -> float:
    """The room temperature below which the safety layer calls for full heat."""
    return float(config.get(CONF_MIN_TEMP_LIMIT, MIN_TEMP_LIMIT))


def lowest_target_over(floor: float) -> float:
    """The lowest target held over a safety floor (DecisionEngine.target_temp says why)."""
    return floor + DEFAULT_TOLERANCE


class OutdoorTrendDict(TypedDict):
    """Outdoor temperature trend from BT1 sensor."""

    trend: str  # "warming", "cooling", "stable", "unknown"
    rate_per_hour: float
    confidence: float


class PowerValidationDict(TypedDict, total=False):
    """Power consumption validation result."""

    valid: bool
    warning: str | None


# Display name of the safety layer. _aggregate_layers looks the layer up by name rather
# than by list position, so reordering the layers cannot silently re-target safety logic.
SAFETY_LAYER_NAME: Final = "Safety"

# Display name of the comfort layer. It is the ONLY layer that can see under-heating caused by a
# negative curve offset: degree minutes are DM = integral(BT25 - S1), so lowering the curve lowers
# S1 and DM improves as the house gets colder. _aggregate_layers looks it up by name to floor a
# cost layer that is coasting the house out of its comfort band.
COMFORT_LAYER_NAME: Final = "Comfort"


@dataclass
class LayerDecision:
    """Decision from a single optimization layer.

    Each layer proposes an offset and provides reasoning.
    """

    name: str  # Layer name for display (e.g., "Safety", "Spot Price", "Comfort")
    offset: float  # Proposed heating curve offset (°C)
    weight: float  # Layer weight/priority (0.0-1.0)
    reason: str  # Human-readable explanation
    # True for layers that optimize for COST (spot price, effect tariff) rather than for
    # comfort, safety, or physics. Cost layers are barred from reducing heat while the
    # thermal-debt layer is recovering - see DecisionEngine._aggregate_layers.
    is_cost_layer: bool = False


def describe_vote(layer: LayerDecision) -> str:
    """A layer's vote as the reasoning shows it: offset, weight, and why."""
    return f"{layer.offset:+.1f}@{layer.weight:.2f} ({layer.reason})"


def voting_layers(layers: list[LayerDecision]) -> list[LayerDecision]:
    """The layers that voted, heaviest first: the order the reasoning shows them in."""
    return sorted((layer for layer in layers if layer.weight > 0), key=lambda layer: -layer.weight)


@dataclass
class OptimizationDecision:
    """Final optimization decision from decision engine.

    Aggregates all layer votes into single decision with explanation.
    """

    offset: float  # Final heating curve offset (°C)
    layers: list[LayerDecision] = field(default_factory=list)
    reasoning: str = ""
    anti_windup_active: bool = False  # True when anti-windup is driving the decision
    is_manual_override: bool = False  # True for user-commanded offsets (force_offset/boost)
    # True when an ABSOLUTE safety path produced this offset: indoor below the safety floor,
    # or degree minutes past DM_THRESHOLD_IMMERSION_LIMIT. The coordinator's offset-volatility
    # blocker must never defer such a decision - it exists to damp price-driven
    # flip-flopping, and holding a cut for 45 minutes past the immersion limit lets DM plunge
    # further while the immersion heater runs.
    is_emergency: bool = False
    # True when the wear guard lowered this offset because the compressor is saturated. The
    # blocker must not hold back that withdrawal either: kept for 45 minutes, a raise the
    # compressor cannot follow only deepens the DM deficit and brings the immersion heater in
    # sooner (F-124). The cap never goes below the pump's own curve, so no cut rides on it.
    saturation_capped: bool = False
    # True when the immersion guard lowered this offset: the room is at or above its floor and
    # degree minutes are heading for the pump's immersion heater. Held for 45 minutes, the cut lets
    # DM reach the immersion start, and the immersion heater then buys heat the room does not need.
    immersion_capped: bool = False


def get_safe_default_decision() -> OptimizationDecision:
    """Get safe default decision when optimization fails.

    Returns zero offset to maintain current operation without changes.
    Used as fallback when optimization engine encounters errors.

    Moved from coordinator._get_safe_default_decision for shared reuse.

    Returns:
        OptimizationDecision with 0.0 offset and safe mode reasoning
    """
    return OptimizationDecision(
        offset=0.0,
        layers=[
            LayerDecision(
                name="Safe Mode",
                offset=0.0,
                weight=1.0,
                reason="Safe mode: optimization unavailable",
            )
        ],
        reasoning="Safe mode active - maintaining current operation",
    )


class DecisionEngine:
    """Multi-layer optimization decision engine.

    Layer priority (highest to lowest):
    1. Safety layer (always enforced)
    2. Emergency layer (degree minutes critical)
    3. Effect tariff protection
    4. Prediction layer (learned pre-heating)
    5. Weather compensation layer (NEW - mathematical flow temp optimization)
    6. Weather prediction
    7. Spot price optimization
    8. Comfort maintenance
    """

    def __init__(
        self,
        price_analyzer,
        effect_manager,
        thermal_model,
        config: "EffektGuardConfigDict",
        thermal_predictor=None,  # Optional predictor
        weather_learner=None,  # Optional weather pattern learner
        heat_pump_model=None,  # Heat pump model profile
    ):
        """Initialize decision engine with dependencies.

        Args:
            price_analyzer: PriceAnalyzer for spot price classification
            effect_manager: EffectManager for peak tracking
            thermal_model: ThermalModel for predictions
            config: Configuration options
            thermal_predictor: Optional ThermalStatePredictor for learned pre-heating
            weather_learner: Optional WeatherPatternLearner for unusual weather detection
            heat_pump_model: Optional heat pump model profile for validation and limits
        """
        self.price = price_analyzer
        self.effect = effect_manager
        self.thermal = thermal_model
        self.config = config
        self.predictor = thermal_predictor
        self.weather_learner = weather_learner
        self.heat_pump_model = heat_pump_model  # Model profile

        # Configuration with defaults. The safety floor first: the target may not go below it.
        self.min_temp_limit = safety_floor_of(config)
        self.target_temp = config.get("target_indoor_temp", DEFAULT_TARGET_TEMP)
        self.tolerance = config.get("tolerance", DEFAULT_TOLERANCE)
        self.tolerance_range = self.tolerance * TOLERANCE_RANGE_MULTIPLIER

        # Optimization mode configuration (comfort/balanced/savings)
        # This affects dead zones, layer weights, and price behavior
        self.update_mode_config()

        # Weather compensation enabled/disabled
        self.enable_weather_compensation = config.get("enable_weather_compensation", True)
        self.weather_comp_weight = config.get(
            "weather_compensation_weight", DEFAULT_WEATHER_COMPENSATION_WEIGHT
        )

        # Adaptive climate system - combines universal zones with learning
        # Automatically detects climate zone from latitude (no country-specific code needed!)
        latitude = config.get("latitude", 59.33)  # Default to Stockholm
        self.climate_system = AdaptiveClimateSystem(
            latitude=latitude, weather_learner=weather_learner
        )

        # Climate zone detector for DM threshold adaptation
        # Uses same latitude, provides context-aware degree minutes thresholds
        self.climate_detector = ClimateZoneDetector(latitude)

        _LOGGER.info(
            "Climate zone: %s (%s) - DM thresholds adapted for %s",
            self.climate_detector.zone_info.name,
            self.climate_detector.zone_key,
            self.climate_detector.zone_info.description,
        )

        # Weather compensation calculator
        # Heat loss coefficient from learned values or config, fallback to default
        heat_loss_coeff = config.get("heat_loss_coefficient", DEFAULT_HEAT_LOSS_COEFFICIENT)
        radiator_output = config.get("radiator_rated_output", None)
        thermal_mass_value = DEFAULT_THERMAL_MASS  # Fallback to default (1.0)
        if thermal_model is not None:
            try:
                tm_attr = getattr(thermal_model, "thermal_mass", None)
                if isinstance(tm_attr, (int, float)):
                    thermal_mass_value = float(tm_attr)
            except (TypeError, AttributeError):
                pass  # Use default if thermal_model is mocked or has no thermal_mass
        heating_type = self._heating_type_for(thermal_mass_value)

        self.weather_comp = WeatherCompensationCalculator(
            heat_loss_coefficient=heat_loss_coeff,
            radiator_rated_output=radiator_output,
            heating_type=heating_type,
        )

        _LOGGER.info(
            "Weather compensation initialized: HC=%.1f W/°C, radiator=%s W, type=%s",
            heat_loss_coeff,
            radiator_output if radiator_output else "not configured",
            heating_type,
        )

        # Weather prediction layer for proactive pre-heating
        self.weather_prediction = WeatherPredictionLayer(
            thermal_mass=thermal_model.thermal_mass if thermal_model else 1.0,
            forecast_horizon=self._forecast_horizon_for(thermal_model),
        )

        # Weather compensation layer for mathematical flow temp optimization
        self.weather_comp_layer = WeatherCompensationLayer(
            weather_comp=self.weather_comp,
            climate_system=self.climate_system,
            weather_learner=self.weather_learner,
            weather_comp_weight=self.weather_comp_weight,
        )

        # Emergency layer for thermal debt response
        self.emergency_layer = EmergencyLayer(
            climate_detector=self.climate_detector,
            heating_type=heating_type,  # Use inferred heating_type (lines 335-342)
            get_thermal_trend=self._get_thermal_trend,
            get_outdoor_trend=self._get_outdoor_trend,
        )

        # Proactive layer for thermal debt prevention
        self.proactive_layer = ProactiveLayer(
            climate_detector=self.climate_detector,
            get_thermal_trend=self._get_thermal_trend,
            heating_type=heating_type,  # Must match EmergencyLayer: one ladder, not two
        )

        # Comfort layer for reactive temperature adjustments
        self.comfort_layer = ComfortLayer(
            mode_config=self.mode_config,
            tolerance_range=self.tolerance_range,
            target_temp=self.target_temp,
        )

        # The immersion guard's degree-minute readings (time, DM, register), outside hot water and
        # at the register as it is now - see _limit_for_immersion.
        self._immersion_readings: deque[tuple[datetime, float, float]] = deque()

        # Where this pump starts its immersion heater, stored across restarts by the coordinator.
        self.immersion_start = ImmersionStart()

        # Whether a warm room waited for cheaper hours on the last decision - see
        # _wait_for_cheaper_hours.
        self._waiting_for_cheaper = False

        # The immersion-limit emergency is reported when it begins and when it ends, not on every
        # cycle it lasts, by control cycle (calculate_decision's cycle). A read reports nothing
        # (_throwaway_copy).
        self._immersion_limit_report = Episode()
        self._reports = True
        self._cycle = 0

        # Manual override state
        self._manual_override_offset: float | None = None
        self._manual_override_until: Optional[datetime] = None
        self._manual_override_one_shot = False

    def _heating_type_for(self, thermal_mass: float) -> str:
        """The heating type from the configuration, or inferred from the owner's thermal mass."""
        if "heating_type" in self.config:
            return self.config["heating_type"]
        if thermal_mass >= THERMAL_MASS_CONCRETE_UFH_THRESHOLD:
            return "concrete_ufh"
        if thermal_mass >= THERMAL_MASS_TIMBER_UFH_THRESHOLD:
            return "timber"
        return "radiator"

    def set_thermal_mass(self, thermal_mass: float) -> None:
        """The owner's thermal mass, and everything the engine derives from it, as setup does.

        Setup derives the heating type, the degree-minute ladder's buffer, the emitter law and the
        weather pre-heat's horizon from it. Changed in the options, only the thermal model took the
        new value: a slab set from 1.0 to 1.8 kept the radiator ladder and a 12-hour horizon where a
        restart builds the slab's and 48 hours.
        """
        self.thermal.thermal_mass = thermal_mass
        heating_type = self._heating_type_for(thermal_mass)
        self.weather_comp.set_heating_type(heating_type)
        self.emergency_layer.set_heating_type(heating_type)
        self.proactive_layer.heating_type = heating_type
        self.weather_prediction.thermal_mass = thermal_mass
        self.weather_prediction.forecast_horizon = self._forecast_horizon_for(self.thermal)

    def _throwaway_copy(self) -> "DecisionEngine":
        """This engine with its own copy of everything a decision records, for a decision nothing
        acts on.

        A decision records the degree minutes and the register it reads (the emergency layer's
        history and anti-windup, the immersion guard's readings and where the immersion heater
        starts), the forecast's bias, its own ask and whether the room
        waited. Kept from a read, these put the read's readings between the control cycle's: a
        second degree-minute sample, a raise dated to the read, a wait no cycle made. A read
        reports nothing either: what is reported belongs to the control cycles.
        """
        engine = copy.copy(self)
        engine._reports = False
        engine._immersion_readings = deque(self._immersion_readings)
        engine.immersion_start = copy.deepcopy(self.immersion_start)
        engine.emergency_layer = copy.copy(self.emergency_layer)
        engine.weather_prediction = copy.deepcopy(self.weather_prediction)
        return engine

    def _end_immersion_limit_report(self, degree_minutes: float) -> None:
        """Report that the immersion-limit emergency is over, where one was going on."""
        if self._immersion_limit_report.gone(self._cycle, self._reports):
            _LOGGER.info("Immersion-limit emergency over (DM %.0f)", degree_minutes)

    def update_mode_config(self) -> None:
        """Update cached mode configuration from current optimization mode.

        Called on init and when mode changes. Caches the mode config to avoid
        repeated lookups during layer calculations.
        """
        mode = self.config.get("optimization_mode", OPTIMIZATION_MODE_BALANCED)
        self.mode_config = MODE_CONFIGS.get(mode, MODE_CONFIGS[OPTIMIZATION_MODE_BALANCED])
        _LOGGER.debug(
            "Optimization mode: %s (dead_zone=%.1f, comfort_mult=%.1f, price_mult=%.1f)",
            mode,
            self.mode_config.dead_zone,
            self.mode_config.comfort_weight_multiplier,
            self.mode_config.price_tolerance_multiplier,
        )

    def set_manual_override(self, offset: float, duration_minutes: int = 0) -> None:
        """Set manual override for heating curve offset.

        Used by force_offset and boost_heating services.

        Args:
            offset: Manual offset value (-10 to +10°C)
            duration_minutes: Duration in minutes (0 = until next cycle)
        """
        self._manual_override_offset = offset

        if duration_minutes > 0:
            self._manual_override_one_shot = False
            # A deadline in UTC. On the local clock `now + timedelta` is wall-clock arithmetic:
            # a 60-minute override set at 02:30 CEST on the night the clocks go back expired at
            # 03:30 CET, 120 real minutes later.
            self._manual_override_until = dt_util.utcnow() + timedelta(minutes=duration_minutes)
            _LOGGER.info(
                "Manual override set: %s°C until %s",
                offset,
                dt_util.as_local(self._manual_override_until).strftime("%Y-%m-%d %H:%M"),
            )
        else:
            self._manual_override_one_shot = True
            self._manual_override_until = None
            _LOGGER.info("Manual override set: %s°C until next cycle", offset)

    def clear_manual_override(self) -> None:
        """Clear manual override, return to automatic optimization."""
        self._manual_override_offset = None
        self._manual_override_until = None
        self._manual_override_one_shot = False
        _LOGGER.info("Manual override cleared")

    def consume_manual_override(self) -> None:
        """Consume an override whose public duration was zero.

        A zero-duration override means one applied control cycle, not forever. Reads and startup
        observation do not consume it because neither reaches the pump.
        """
        if self._manual_override_one_shot:
            self.clear_manual_override()

    def _check_manual_override(self) -> float | None:
        """Check if manual override is active and still valid.

        Returns:
            Override offset if active, None if expired or not set
        """
        if self._manual_override_offset is None:
            return None

        # Check if time-based override expired
        if self._manual_override_until:
            if dt_util.utcnow() >= self._manual_override_until:
                _LOGGER.info("Manual override expired, returning to automatic")
                self.clear_manual_override()
                return None

        return self._manual_override_offset

    def _absolute_safety_floor(self, nibe_state) -> float | None:
        """Lowest offset the system may apply regardless of user intent or cost.

        These are the two conditions the project treats as non-negotiable:
          - indoor below min_temp_limit: the house is getting dangerously cold - maximum heat.
          - degree minutes at or past DM_THRESHOLD_IMMERSION_LIMIT: the compressor is flat out and
            the immersion heater is running. A cut here deepens a real shortfall, so the offset may
            not go below 0 (a raise would only buy immersion heat, F-124).

        Applied as a FLOOR, not a replacement: a user asking for MORE heat than safety
        requires still gets what they asked for. Only a command that would leave the
        system below the safety floor is raised to it.

        The indoor check is skipped when the reading is not a measurement (no room
        sensor): DEFAULT_INDOOR_TEMP sits above min_temp_limit, so trusting it would
        mean the floor could never engage on such a system. DM still protects it.

        Returns:
            The minimum permitted offset (°C), or None when neither condition applies.
        """
        if getattr(nibe_state, "indoor_temp_valid", True) and (
            nibe_state.indoor_temp < self.min_temp_limit
        ):
            return SAFETY_EMERGENCY_OFFSET
        if nibe_state.degree_minutes <= DM_THRESHOLD_IMMERSION_LIMIT:
            return 0.0
        return None

    def _get_thermal_trend(self) -> dict:
        """Get current indoor temperature trend data.

        Returns:
            Dictionary with trend info, or empty dict if unavailable
        """
        if self.predictor and len(self.predictor.state_history) >= 8:
            return self.predictor.get_current_trend()
        return {
            "trend": "unknown",
            "rate_per_hour": 0.0,
            "confidence": 0.0,
            "samples": 0,
        }

    def _outdoor_mean_past_day(self, now: datetime) -> float | None:
        """The measured outdoor mean over the 24 h before `now`, once readings cover all of it.

        The predictor's history is restored from storage at start-up, so after an outage it can be
        days old or have hours missing, and its mean is then not the past day's. It counts only
        while no forecast period of the day went unread; until then the forecast stands in.
        """
        history = list(self.predictor.state_history) if self.predictor else []
        if not history:
            return None
        start = now - timedelta(hours=WEATHER_DAILY_MEAN_HOURS)
        readings = [s for s in history if start <= s.timestamp <= now]
        times = [start, *sorted(s.timestamp for s in readings), now]
        unread = max(later - earlier for earlier, later in zip(times, times[1:]))
        if unread > timedelta(hours=WEATHER_FORECAST_PERIOD_HOURS):
            return None
        return sum(s.outdoor_temp for s in readings) / len(readings)

    def _get_outdoor_trend(self) -> OutdoorTrendDict:
        """Get outdoor temperature trend (BT1 real-time).

        Returns:
            Outdoor trend data or empty if not available
        """
        if hasattr(self, "predictor") and self.predictor:
            outdoor_trend = self.predictor.get_outdoor_trend()
            return {
                "trend": outdoor_trend.get("trend", "unknown"),
                "rate_per_hour": outdoor_trend.get("rate_per_hour", 0.0),
                "confidence": outdoor_trend.get("confidence", 0.0),
            }
        return {"trend": "unknown", "rate_per_hour": 0.0, "confidence": 0.0}

    @property
    def raises_fade(self) -> bool:
        """Heat bought for later fades as the pump speeds up (PriceAnalyzer.evaluate_layer).

        Where the heat source does not weaken with the weather: a profile with no declared bivalent
        temperature, an exhaust-air or ground-source machine. An outdoor-air pump cannot heat the
        house alone below its bivalent point, and needs what it banks in a cheap hour for a colder
        one: faded, the simulator's F2040 left its room 190 minutes under the band in a cold snap
        and burned more immersion heat (sim_harness nordic_coldsnap_jan2024, steady_winter_feb2024).

        Read from the model the engine runs with, at every decision: setup attaches the model after
        building the engine (_create_coordinator), and a flag stored at construction stayed off on
        every Home Assistant install while the simulator, built with the model, ran it.
        """
        model = self.heat_pump_model
        return model is not None and not getattr(model, "bivalent_temp_c", 0.0)

    @property
    def target_temp(self) -> float:
        """The indoor temperature being aimed for."""
        return self._target_temp

    @target_temp.setter
    def target_temp(self, target: float) -> None:
        """Refuse a target the safety layer would answer with an emergency.

        Below min_temp_limit the safety layer commands MAX_OFFSET. The comfort layer drives TOWARD
        the target - so a target below the floor means comfort pulls the house down into the
        emergency zone and safety hauls it back out, MIN_OFFSET to MAX_OFFSET, on a real compressor,
        for as long as the setpoint stands. And the safety boost carries is_emergency=True, so it
        bypasses the volatility blocker that exists to stop precisely that thrashing. Measured, with
        a target of 15 °C: -10.00 at 19.0 °C, +10.00 at 17.9 °C. (Audit F-085.)

        Even AT the floor it is wrong: the house would sit at its target with the emergency trigger
        0.0 °C below it, and ordinary control noise would fire a full boost. So the lowest target
        this system can hold is one default tolerance clear of the floor.

        Enforced in the setter, not in the callers. The climate entity no longer OFFERS a lower
        target - and that does nothing for the owner who set one before this landed, because Home
        Assistant keeps the stored value across the upgrade. Stored options, a hot reload, a
        migration, a hand-edited entry: they all assign this attribute, and they are all refused.
        """
        lowest = lowest_target_over(self.min_temp_limit)
        if target < lowest:
            _LOGGER.warning(
                "Target %.1f°C cannot be held - the safety layer treats anything below %.1f°C as an "
                "emergency, so this target could only be met by fighting it. Holding %.1f°C.",
                target,
                self.min_temp_limit,
                lowest,
            )
            target = lowest

        self._target_temp = target

    def calculate_decision(
        self,
        nibe_state,
        price_data,
        weather_data,
        current_peak: float,
        current_power: float,
        temp_lux_active: bool = False,
        dhw_heating_end: datetime | None = None,
        compressor_saturated: bool = False,
        record: bool = True,
        cycle: int | None = None,
    ) -> OptimizationDecision:
        """Calculate optimal heating offset using multi-layer approach.

        Decision layers (ordered by priority):
        1. Manual override (if active)
        2. Safety layer: Prevent extreme temperatures
        3. Emergency layer: Respond to critical degree minutes
        4. Effect tariff layer: Peak protection
        5. Weather prediction layer: Pre-heat before cold
        6. Spot price layer: Base optimization
        7. Comfort layer: Stay within tolerance

        Args:
            nibe_state: Current NIBE heat pump state
            price_data: Spot price data (native 15-min intervals)
            weather_data: Weather forecast data
            current_peak: Current monthly peak threshold (kW) - from peak_this_month sensor
            current_power: Current whole-house power consumption (kW) - from peak_today sensor
            compressor_saturated: CompressorSaturation's verdict - no frequency left to give
            record: False for a decision nothing acts on - Home Assistant's read-only refresh. It
                decides on a throwaway copy of what decisions record (see _throwaway_copy), so it
                decides as a control cycle would at that moment and the engine records nothing of it.
            cycle: The coordinator's number for this control cycle, which counts the cycles that do
                not ask the engine too; without one, each recorded decision is the next cycle.

        Returns:
            OptimizationDecision with offset, reasoning, and layer votes
        """
        if not record:
            return self._throwaway_copy().calculate_decision(
                nibe_state,
                price_data,
                weather_data,
                current_peak,
                current_power,
                temp_lux_active,
                dhw_heating_end,
                compressor_saturated,
            )

        _LOGGER.debug("Calculating optimization decision")
        self._cycle = self._cycle + 1 if cycle is None else cycle

        # Where this pump starts its immersion heater: read every cycle, a manual override included.
        self.immersion_start.update(nibe_state)

        # Classify the day's prices, under a manual override too: hot water still runs on them.
        if price_data:
            self.price.update_prices(price_data)

        # Check for manual override first.
        #
        # A user command is authoritative, but it is NOT permitted to hold the system
        # below the absolute safety floor. force_offset(-10) held for hours while the
        # house drops below the safety floor, or while DM sits past the immersion limit, is not a
        # preference - it is a fault. The floor only ever raises the offset, so a user
        # asking for MORE heat (e.g. boost_heating) is passed through untouched.
        manual_override = self._check_manual_override()
        if manual_override is not None:
            # The layers do not run under a command, so an immersion-limit emergency ends here when
            # degree minutes come back above the limit.
            if nibe_state.degree_minutes > DM_THRESHOLD_IMMERSION_LIMIT:
                self._end_immersion_limit_report(nibe_state.degree_minutes)
            safety_floor = self._absolute_safety_floor(nibe_state)

            if safety_floor is not None and manual_override < safety_floor:
                _LOGGER.warning(
                    "Manual override %.1f°C raised to %.1f°C: absolute safety floor active "
                    "(indoor %.1f°C, DM %.0f)",
                    manual_override,
                    safety_floor,
                    nibe_state.indoor_temp,
                    nibe_state.degree_minutes,
                )
                return OptimizationDecision(
                    offset=self._clamp_offset(safety_floor),
                    layers=[
                        LayerDecision(
                            name=SAFETY_LAYER_NAME,
                            offset=safety_floor,
                            weight=LAYER_WEIGHT_SAFETY,
                            reason=(
                                f"room {nibe_state.indoor_temp:.1f}°C, "
                                f"DM {nibe_state.degree_minutes:.0f}"
                            ),
                        )
                    ],
                    reasoning=(
                        f"Manual override {manual_override:+.1f} → {safety_floor:+.1f} "
                        f"(safety floor)"
                    ),
                    is_manual_override=True,
                    is_emergency=True,
                )

            _LOGGER.debug("Using manual override: %.2f°C", manual_override)
            return OptimizationDecision(
                offset=self._clamp_offset(manual_override),
                layers=[
                    LayerDecision(
                        name="Manual Override",
                        offset=manual_override,
                        weight=1.0,
                        reason="set by you",
                    )
                ],
                reasoning=f"Manual override {manual_override:+.1f}",
                is_manual_override=True,
            )

        # Validate power consumption if model available. A missing reading (power_kw None: no
        # sensor, and the adapter's own estimate failed) has nothing to validate; compared, it
        # raised TypeError, and the coordinator's safe default wrote 0 °C for that cycle.
        if self.heat_pump_model and getattr(nibe_state, "power_kw", None) is not None:
            validation = self._validate_power_consumption(
                nibe_state.power_kw, nibe_state.outdoor_temp
            )
            if validation["warning"]:
                _LOGGER.debug(validation["warning"])

        # Update comfort layer with current state before evaluation
        self.comfort_layer.mode_config = self.mode_config
        self.comfort_layer.tolerance_range = self.tolerance_range
        self.comfort_layer.target_temp = self.target_temp

        # Calculate all layer decisions (ordered by priority)
        # Note: We call evaluate_layer() directly on layer objects instead of using wrappers

        # 1. Safety Layer (Inline)
        safety_decision = self._safety_layer(nibe_state)

        # Check volatility once for reuse across all layers
        is_volatile = get_volatile_info(self.price, price_data).is_volatile

        # The lowest room the mode accepts before it buys heat - the degree-minute ladder's raises
        # and the pump's immersion heater both wait for a room below it. Never under the safety
        # floor: there the room gets full heat in every mode.
        room_floor = max(
            self.min_temp_limit, self.target_temp - self.mode_config.room_floor_below_target
        )

        # 2. Emergency Layer
        emergency_decision = self.emergency_layer.evaluate_layer(
            nibe_state=nibe_state,
            weather_data=weather_data,
            target_temp=self.target_temp,
            tolerance_range=self.tolerance_range,
            room_floor=room_floor,
            is_volatile=is_volatile,
        )

        # 3. Proactive Layer
        proactive_decision = self.proactive_layer.evaluate_layer(
            nibe_state=nibe_state,
            weather_data=weather_data,
            target_temp=self.target_temp,
            room_floor=room_floor,
            is_volatile=is_volatile,
        )

        # 4. Effect Layer
        effect_result = self.effect.evaluate_layer(
            current_peak=current_peak,
            current_power=current_power,
            thermal_trend=self._get_thermal_trend(),
            enable_peak_protection=self.config.get("enable_peak_protection", True),
        )
        effect_decision = LayerDecision(
            name=effect_result.name,
            offset=effect_result.offset,
            weight=effect_result.weight,
            reason=effect_result.reason,
            is_cost_layer=True,  # Effect tariff optimizes cost, not comfort or safety
        )

        # 5. Learned Pre-heat: a room forecast proven on later hours. Thermal-debt recovery and
        # anti-windup are the ladder's.
        prediction_decision = LayerDecision(
            name="Learned Pre-heat", offset=0.0, weight=0.0, reason="Not asked"
        )
        if (
            self.predictor
            and self.thermal
            and self.config.get("enable_weather_prediction", True)
            and getattr(emergency_decision, "tier", "")
            not in (*DM_RECOVERY_TIERS, DM_TIER_EMERGENCY)
            and not getattr(emergency_decision, "anti_windup_active", False)
        ):
            pred_result = self.predictor.evaluate_layer(
                nibe_state=nibe_state,
                weather_data=weather_data,
                target_temp=self.target_temp,
                thermal_model=self.thermal,
                compressor_saturated=compressor_saturated or self._at_published_maximum(nibe_state),
            )
            prediction_decision = LayerDecision(
                name=pred_result.name,
                offset=pred_result.offset,
                weight=pred_result.weight,
                reason=pred_result.reason,
            )

        # 6. Weather Compensation Layer
        comp_result = self.weather_comp_layer.evaluate_layer(
            nibe_state=nibe_state,
            weather_data=weather_data,
            target_temp=self.target_temp,
            enable_weather_compensation=self.enable_weather_compensation,
            temp_lux_active=temp_lux_active,
            dhw_heating_end=dhw_heating_end,
        )
        comp_decision = LayerDecision(
            name=comp_result.name,
            offset=comp_result.offset,
            weight=comp_result.weight,
            reason=comp_result.reason,
        )

        # 8. Price Layer, ahead of 7: the weather pre-heat buys its heat in the price layer's cheap
        # quarters.
        price_result = self.price.evaluate_layer(
            nibe_state=nibe_state,
            price_data=price_data,
            thermal_mass=self.thermal.thermal_mass if self.thermal else 1.0,
            target_temp=self.target_temp,
            tolerance=self.tolerance,
            mode_config=self.mode_config,
            enable_price_optimization=self.config.get("enable_price_optimization", True),
            raises_fade=self.raises_fade,
        )
        price_decision = LayerDecision(
            name=price_result.name,
            offset=price_result.offset,
            weight=price_result.weight,
            reason=price_result.reason,
            is_cost_layer=True,  # Spot price optimizes cost, not comfort or safety
        )

        # 7. Weather Prediction Layer
        weather_result = self.weather_prediction.evaluate_layer(
            nibe_state=nibe_state,
            weather_data=weather_data,
            thermal_trend=self._get_thermal_trend(),
            enable_weather_prediction=self.config.get("enable_weather_prediction", True),
            past_day_mean=self._outdoor_mean_past_day(nibe_state.timestamp),
            price_classification=price_result.classification,
        )
        weather_decision = LayerDecision(
            name=weather_result.name,
            offset=weather_result.offset,
            weight=weather_result.weight,
            reason=weather_result.reason,
        )

        # 9. Comfort Layer
        comfort_result = self.comfort_layer.evaluate_layer(nibe_state=nibe_state)
        comfort_decision = LayerDecision(
            name=comfort_result.name,
            offset=comfort_result.offset,
            weight=comfort_result.weight,
            reason=comfort_result.reason,
        )

        layers = [
            safety_decision,
            emergency_decision,
            proactive_decision,
            effect_decision,
            prediction_decision,
            comp_decision,
            weather_decision,
            price_decision,
            comfort_decision,
        ]
        # The learned pre-heat's vote never lowers the layers' result: a raise no higher than what
        # the other layers already average to would pull it down, so it stands aside.
        others = [layer for layer in layers if layer is not prediction_decision]
        if prediction_decision.weight > 0.0 and prediction_decision.offset <= (
            self._weighted_average(others)
        ):
            layers[layers.index(prediction_decision)] = replace(
                prediction_decision, weight=0.0, reason="The other layers ask for as much"
            )

        # HOW FAR OUT OF ITS COMFORT BAND IS THE HOUSE? A cost layer is allowed to coast it around
        # inside that band - that is the thermal battery - but not out of it, and degree minutes
        # cannot tell the difference (see _aggregate_layers step 4).
        starvation = self._starvation_fraction(nibe_state)

        # Aggregate layers with priority weighting
        raw_offset = self._aggregate_layers(layers, starvation=starvation)
        if getattr(emergency_decision, "tier", "") != DM_TIER_EMERGENCY:
            self._end_immersion_limit_report(nibe_state.degree_minutes)
        raw_offset, wait_note = self._wait_for_cheaper_hours(
            raw_offset,
            nibe_state,
            price_data,
            weather_data,
            price_result.classification,
            emergency_decision,
        )

        raw_offset, warm_weather_note = self._coast_for_warmer_weather(
            raw_offset, nibe_state, weather_data, room_floor, emergency_decision
        )

        # NEW: Trend-aware damping to prevent overshoot/undershoot
        thermal_trend = self._get_thermal_trend()
        trend_rate = thermal_trend.get("rate_per_hour", 0.0)

        if is_warming_rapidly(thermal_trend):
            # House warming rapidly
            if raw_offset > 0:
                # Heating + Warming -> Damp to prevent overshoot
                damping_factor = TREND_DAMPING_WARMING
            else:
                # Cooling + Warming -> Maintain full cooling (don't damp)
                # If we are trying to cool and house is warming, we need full power!
                damping_factor = TREND_DAMPING_NEUTRAL

        elif is_cooling_rapidly(thermal_trend):
            # House cooling rapidly
            if raw_offset > 0:
                # Heating + Cooling -> Boost to prevent undershoot
                # But only if not already at high offset (safety limit)
                if raw_offset < TREND_BOOST_OFFSET_LIMIT:
                    damping_factor = TREND_DAMPING_COOLING_BOOST
                else:
                    damping_factor = TREND_DAMPING_NEUTRAL
            else:
                # Cooling + Cooling -> Damp to prevent undershoot (reduce cooling)
                # If we are trying to cool and house is cooling fast, back off
                damping_factor = TREND_DAMPING_WARMING  # Reuse 0.75 factor
        else:
            # Normal rate of change
            damping_factor = TREND_DAMPING_NEUTRAL

        asked_offset = raw_offset * damping_factor
        trend_note = ""
        if damping_factor != TREND_DAMPING_NEUTRAL:
            direction = "warming" if trend_rate > 0 else "cooling"
            trend_note = adjusted(
                f"Room {direction} {abs(trend_rate):.2f}°C/h", raw_offset, asked_offset
            )

        worn_offset, wear_note = self._limit_for_compressor_wear(
            asked_offset, nibe_state, compressor_saturated, trend_rate
        )
        final_offset, immersion_note = self._limit_for_immersion(
            worn_offset, nibe_state, room_floor
        )

        notes = [
            note
            for note in (wait_note, warm_weather_note, trend_note, wear_note, immersion_note)
            if note
        ]
        reasoning = self._generate_reasoning(layers, notes)

        # Propagate anti-windup flag from emergency layer to final decision (Feb 2026)
        # When anti-windup is active, the coordinator must bypass the volatile blocker
        # to allow the offset reduction to take effect immediately.
        # Physics: Anti-windup detects that raising S1 is making DM worse (BT25-S1 gap grows).
        # The volatile blocker must not block this safety-critical reduction.
        anti_windup = getattr(emergency_decision, "anti_windup_active", False)

        # An ABSOLUTE safety path tells the coordinator's offset-volatility blocker not to defer this
        # decision: that blocker damps price-driven flip-flopping, and deferring an immersion-limit
        # recovery for 45 minutes lets DM keep falling while the immersion heater runs.
        is_emergency = (
            safety_decision.weight >= LAYER_WEIGHT_SAFETY
            or getattr(emergency_decision, "tier", "") == DM_TIER_EMERGENCY
        )

        return OptimizationDecision(
            offset=final_offset,
            layers=layers,
            reasoning=reasoning,
            anti_windup_active=anti_windup,
            is_emergency=is_emergency,
            saturation_capped=worn_offset < asked_offset,
            immersion_capped=final_offset < worn_offset,
        )

    def _safety_layer(self, nibe_state) -> LayerDecision:
        """Safety layer: Enforce absolute minimum temperature only.

        The upper limit is handled dynamically by the comfort layer, based on the user's
        target temperature + tolerance setting.

        This ensures temperature control adapts to user preferences rather
        than using a fixed maximum that may be inappropriate.

        Hard limit: min_temp_limit, 18 °C unless the owner set a lower one
        This layer always has maximum weight.

        Args:
            nibe_state: Current NIBE state

        Returns:
            LayerDecision with safety constraints
        """
        indoor_temp = nibe_state.indoor_temp

        # Abstain when the indoor reading is a placeholder rather than a measurement.
        # DEFAULT_INDOOR_TEMP (21.0) is above the safety floor, so a system with no
        # room sensor would otherwise report "OK" forever and this layer could never fire.
        # Such systems are protected by the degree-minute path instead.
        if not getattr(nibe_state, "indoor_temp_valid", True):
            return LayerDecision(
                name=SAFETY_LAYER_NAME,
                offset=0.0,
                weight=0.0,
                reason="No indoor sensor - abstaining (degree minutes protect this system)",
            )

        if indoor_temp < self.min_temp_limit:
            # Too cold - emergency heating
            offset = SAFETY_EMERGENCY_OFFSET
            return LayerDecision(
                name=SAFETY_LAYER_NAME,
                offset=offset,
                weight=LAYER_WEIGHT_SAFETY,
                reason=f"room {indoor_temp:.1f}°C under {self.min_temp_limit:.1f}°C",
            )
        else:
            # Within safe limits (no fixed upper limit - comfort layer handles dynamically)
            return LayerDecision(
                name=SAFETY_LAYER_NAME,
                offset=0.0,
                weight=0.0,
                reason="OK",
            )

    def _wait_for_cheaper_hours(
        self,
        offset: float,
        nibe_state,
        price_data,
        weather_data,
        classification: QuarterClassification | None,
        emergency_decision,
    ) -> tuple[float, str]:
        """In an expensive quarter, a warm room waits for the cheaper hours close ahead.

        When the expensive morning starts, heat from the night is still on its way out of the slab,
        and the day warms the house on its own. So in an EXPENSIVE or PEAK quarter, with cheaper
        hours close ahead (PriceAnalyzer.cheaper_hours_ahead), a room WAIT_CHEAPER_ROOM_OVER or more
        over its target holds the offset at OVERSHOOT_PROTECTION_DEEPEST on a day the forecast warms
        WAIT_CHEAPER_WARMING or more within WAIT_CHEAPER_WARMING_HOURS. On a day that does not warm,
        the heat held back came back at full speed. The hold is deep, and it is not a vote among
        the layers: a pump racing to repay degree minutes slows only once they rise, and a cut that
        leaves the register at -1 or above barely moves them. Once the room waits it keeps waiting
        until the expensive run, the warm room or the cheaper hours end. Never while the
        thermal-debt ladder recovers.

        Returns:
            (offset, note): the offset to carry on with, and the note for the reasoning
        """
        waiting = self._waiting_for_cheaper
        self._waiting_for_cheaper = False
        tier = getattr(emergency_decision, "tier", "")
        if (
            classification not in (QuarterClassification.EXPENSIVE, QuarterClassification.PEAK)
            or not getattr(nibe_state, "indoor_temp_valid", True)
            # Rounded: a room read in 0.1 °C steps gives 21.4 - 21.0 = 0.3999...
            or round(nibe_state.indoor_temp - self.target_temp, 2) < WAIT_CHEAPER_ROOM_OVER
            or tier == DM_TIER_EMERGENCY
            or tier in DM_RECOVERY_TIERS
        ):
            return offset, ""
        if not waiting:
            rise = forecast_rise(weather_data, WAIT_CHEAPER_WARMING_HOURS)
            if rise is None or rise < WAIT_CHEAPER_WARMING:
                return offset, ""
        cheaper = self.price.cheaper_hours_ahead(price_data, nibe_state.timestamp)
        if cheaper is None:
            return offset, ""
        self._waiting_for_cheaper = True
        if offset <= OVERSHOOT_PROTECTION_DEEPEST:
            return offset, ""
        return OVERSHOOT_PROTECTION_DEEPEST, adjusted(
            "Warm room waits for cheaper hours", offset, OVERSHOOT_PROTECTION_DEEPEST, cheaper
        )

    def _coast_for_warmer_weather(
        self, offset: float, nibe_state, weather_data, room_floor: float, emergency_decision
    ) -> tuple[float, str]:
        """Withhold heat before a warm afternoon while the measured room has headroom.

        A heating-only pump cannot remove the heat stored before the outdoor temperature reaches
        the house's balance point. The existing hourly forecast window can reveal that warmth
        before the room itself overheats. Recovery tiers abstain; the downstream control and
        register guards still decide what reaches the pump. The early full cut is limited to
        radiators: on underfloor heating it added cold time in two of the simulator's three
        underfloor houses in the May replay (125 to 170 and 135 to 220 minutes below the band).
        The room must also stand WARM_WEATHER_COAST_SAFETY_MARGIN above min_temp_limit: with a low
        target that limit is the mode's floor. And it must be no more than
        WARM_WEATHER_COAST_BELOW_TARGET under the target: ending the cut does not bring back the
        heat it withheld, and a room coasted down to Savings' floor went under it when the
        forecast warmth did not come. No learned room model is required.
        """
        tier = getattr(emergency_decision, "tier", "")
        if (
            not self.config.get("enable_weather_prediction", True)
            or self.weather_comp.is_underfloor
            or not getattr(nibe_state, "indoor_temp_valid", True)
            or not math.isfinite(nibe_state.indoor_temp)
            or self._absolute_safety_floor(nibe_state) is not None
            or round(nibe_state.indoor_temp - room_floor, 2) < WARM_WEATHER_COAST_FLOOR_MARGIN
            or round(nibe_state.indoor_temp - self.min_temp_limit, 2)
            < WARM_WEATHER_COAST_SAFETY_MARGIN
            or round(self.target_temp - nibe_state.indoor_temp, 2) > WARM_WEATHER_COAST_BELOW_TARGET
            or tier in DM_RECOVERY_TIERS
            or tier == DM_TIER_EMERGENCY
            or not weather_data
        ):
            return offset, ""
        future = ThermalStatePredictor.forecast_temperatures(
            weather_data, int(WEATHER_FORECAST_HORIZON)
        )
        if not future or max(future) < self.weather_comp.balance_point_temp(self.target_temp):
            return offset, ""
        if offset <= MIN_OFFSET:
            return offset, ""
        return MIN_OFFSET, adjusted("Room coasts before warmer weather", offset, MIN_OFFSET)

    def _limit_for_compressor_wear(
        self, offset: float, nibe_state, saturated: bool, trend_rate: float
    ) -> tuple[float, str]:
        """Ask a saturated compressor for no more than its own curve, unless the room needs it.

        The offset works by raising the pump's calculated supply setpoint, S1. That only produces
        compressor heat while the compressor has frequency left to give. Saturated
        (CompressorSaturation) it has none: a positive offset holds S1 where the supply cannot
        follow, and all it buys is a DEEPER degree-minute deficit, because DM = integral(BT25 - S1)
        - and with it the immersion heater, sooner and on a higher step (F-124).

        So a room at the top of its comfort band or above gets the pump's own curve, offset 0: a
        raise is declined and one already made is withdrawn. Lower in the band a share of the raise
        passes - half at the target, all of it at the band's lower edge, where immersion heat is
        the heat the house is short of. Starting at the target instead left a house that the guard
        had kept from banking immersion heat colder than the band through a peak-price cut or a
        boost to the ventilation (closed loop on the owner's F750). A cooling room earns a share
        too, all of it once it falls at WEAR_GUARD_COOLING_RATE: on a slab the room falls for hours
        after the guard holds back, and what was held back is the reserve the house lacks by the
        time it reaches the band's lower edge. The share grows with the rate from
        WEAR_GUARD_STEADY_ROOM_RATE instead of switching on the slope's sign: a steady room read to
        0.1 °C has a two-hour slope that flips between -0.05 and +0.05 °C/h, and a sign test moved
        a saturated compressor's whole raise on and off the register with it. A cut stands, and the absolute safety floor bounds the cap: below
        min_temp_limit the house gets everything.

        The register holds whole degrees and moves only once the ask is a whole degree away from
        it, so two more rules make the cap reach the pump (closed loop, owner's F750 + slab, six
        plant fits, Oct-Dec 2025 and Jan-Feb 2026: immersion 3410 -> 3200 kWh over the 12 runs,
        cost against NIBE alone at the same mean room +73 -> +55 SEK per run, comfort unchanged):

        - Saturated at the maximum frequency its pump publishes, the register lands on the whole
          degree nearest to what the guard allows. A withdrawal of less than one degree used to
          stay on the pump - the guard capped at +0.4 and the register kept +1 - and every minute
          of it was degree-minute debt. A pump that publishes no maximum keeps the old rule: its
          verdict rests on a learned ceiling that our own cut moves, and landing the withdrawal
          there added reversals and cold minutes (repository simulator, F2040).
        - At the maximum frequency its pump publishes the compressor has none left, even while DM
          still holds and the saturation verdict waits for it to fall: a raise above what the
          register holds gets only the room's share. Nothing already on the register is withdrawn
          here; that is the saturated verdict's job.
        """
        cap = max(0.0, self._absolute_safety_floor(nibe_state) or 0.0)
        at_max = not saturated and self._at_published_maximum(nibe_state)
        if not (saturated or at_max):
            return offset, ""
        register = float(getattr(nibe_state, "current_offset", 0.0) or 0.0)
        if at_max:
            cap = max(cap, register)
        if offset <= cap:
            return offset, ""

        cooling = (trend_rate - WEAR_GUARD_STEADY_ROOM_RATE) / (
            WEAR_GUARD_COOLING_RATE - WEAR_GUARD_STEADY_ROOM_RATE
        )
        need = min(max(cooling, 0.0), 1.0)
        if getattr(nibe_state, "indoor_temp_valid", True):
            short = self.target_temp + self.tolerance_range - nibe_state.indoor_temp
            need = max(short / (2 * self.tolerance_range), need)
        held = cap + (offset - cap) * need
        if saturated and self._publishes_maximum(nibe_state):
            nearest = float(math.floor(held + 0.5))
            if nearest < register:
                held = nearest
        if held >= offset or math.isclose(held, offset):
            return offset, ""

        state = "at max" if at_max else "saturated"
        _LOGGER.debug(
            "Compressor %s: offset %.2f°C capped at %.2f°C. A higher setpoint buys no heat "
            "from a compressor with no frequency left - only a deeper DM deficit and immersion heat.",
            state,
            offset,
            held,
        )
        return held, adjusted(f"Compressor {state}", offset, held)

    @staticmethod
    def _publishes_maximum(nibe_state) -> bool:
        """The pump reports the maximum frequency it allows itself right now (43123, 31043)."""
        return isinstance(getattr(nibe_state, "compressor_hz_max", None), (int, float))

    @classmethod
    def _at_published_maximum(cls, nibe_state) -> bool:
        """Heating, within COMPRESSOR_SATURATION_BAND_HZ of the maximum frequency the pump publishes."""
        hz = getattr(nibe_state, "compressor_hz", None)
        return (
            getattr(nibe_state, "is_hot_water", None) is False
            and cls._publishes_maximum(nibe_state)
            and isinstance(hz, (int, float))
            and hz >= nibe_state.compressor_hz_max - COMPRESSOR_SATURATION_BAND_HZ
        )

    def _limit_for_immersion(
        self, offset: float, nibe_state, room_floor: float
    ) -> tuple[float, str]:
        """Keep degree minutes off the pump's immersion heater while the room needs no heat.

        DM = integral(BT25 - S1). After a cut the slab is cold and the supply lags far behind a
        restored S1, so DM falls by hundreds an hour; in cold weather it keeps falling at the
        curve's own S1 once the compressor has no frequency left. Either way the pump starts its
        immersion heater where DM crosses its own setting, whatever the room says, and buys heat at
        a COP of 1 for a room at or above its floor - most of the immersion heat the closed loop on
        the owner's F750 + slab bought.

        So while a measured room is at or above its floor, DM approaches the immersion start slowly
        and stops short of it. From IMMERSION_GUARD_ENGAGE_DM above the start it may fall toward a
        hold point IMMERSION_GUARD_HOLD_DM above it at (DM - hold point) /
        IMMERSION_GUARD_APPROACH_HOURS per hour, and must rise back from below. The cap is the
        register plus the whole steps that close the gap between the rate measured and the rate
        allowed - a step moves DM_PER_HOUR_PER_OFFSET_STEP - so it cuts while DM falls too fast and
        lets the offset back up as the water warms. The compressor keeps its speed while DM falls;
        only the immersion heater is kept out. Within IMMERSION_GUARD_FADE of the floor the cap
        fades into the layers' ask; below the floor the heat is the room's, and past
        DM_THRESHOLD_IMMERSION_LIMIT the emergency tier's floor at 0 is the room's too - above its
        floor the room overrides it here.

        The rate is judged on readings at the register as it is now and outside hot water (DM
        falls while the compressor heats the tank), once they span
        IMMERSION_GUARD_MIN_SPAN_MINUTES; until then the register holds. Above the profile's
        compressor_start_dm, where DM falls in every ordinary pause, it may fall as fast as leaves
        the guard time to react (IMMERSION_GUARD_PAUSE_HOURS). The immersion start is as the pump
        has shown it (immersion_start_in_force). Without a room sensor, or without a model profile,
        nothing is guarded.
        """
        immersion_start = self.immersion_start_in_force()
        if immersion_start is None:
            return offset, ""
        register = float(getattr(nibe_state, "current_offset", 0.0) or 0.0)
        readings = self._immersion_readings
        if nibe_state.is_hot_water or (readings and readings[-1][2] != register):
            readings.clear()
        if nibe_state.is_hot_water:
            return offset, ""
        now = nibe_state.timestamp
        degree_minutes = float(nibe_state.degree_minutes)
        readings.append((now, degree_minutes, register))
        window = timedelta(minutes=DM_RATE_WINDOW_MINUTES).total_seconds()
        while seconds_between(readings[0][0], now) > window:
            readings.popleft()

        if not getattr(nibe_state, "indoor_temp_valid", True):
            return offset, ""
        above_floor = nibe_state.indoor_temp - room_floor
        if above_floor < 0 or degree_minutes > immersion_start + IMMERSION_GUARD_ENGAGE_DM:
            return offset, ""

        span = seconds_between(readings[0][0], now)
        if span < timedelta(minutes=IMMERSION_GUARD_MIN_SPAN_MINUTES).total_seconds():
            cap = register
        else:
            rate = (degree_minutes - readings[0][1]) / (span / timedelta(hours=1).total_seconds())
            pausing = degree_minutes > self.heat_pump_model.compressor_start_dm
            allowed = (immersion_start + IMMERSION_GUARD_HOLD_DM - degree_minutes) / (
                IMMERSION_GUARD_PAUSE_HOURS if pausing else IMMERSION_GUARD_APPROACH_HOURS
            )
            # Whole steps only, toward zero: the register holds until a step is due either way.
            cap = register + float(int((rate - allowed) / DM_PER_HOUR_PER_OFFSET_STEP))
        cap = self._clamp_offset(cap)
        if offset <= cap:
            return offset, ""

        held = offset + (cap - offset) * min(above_floor / IMMERSION_GUARD_FADE, 1.0)
        # DEBUG, not INFO: on a pump whose immersion heater starts shallow (an S1155 at -460)
        # the guard is engaged in all ordinary running, and the decision's own reasoning
        # already carries it.
        _LOGGER.debug(
            "Immersion guard: offset %.2f°C capped at %.2f°C. The room (%.1f°C) is at or above its "
            "floor (%.1f°C) and DM %.0f is heading for the pump's immersion heater (%.0f).",
            offset,
            held,
            nibe_state.indoor_temp,
            room_floor,
            degree_minutes,
            immersion_start,
        )
        return held, adjusted(
            "Immersion heat",
            offset,
            held,
            f"DM {degree_minutes:.0f}, starts at {immersion_start:.0f}",
        )

    def immersion_start_in_force(self) -> float | None:
        """Where this pump starts its immersion heater, or None without a model profile.

        The model profile's immersion_start_dm is the pump's factory setting, and an installer can
        move it: the owner's F750 starts at -1450, its profile says -700, so the guard held its
        degree minutes far short of an immersion heater that was nowhere near. Once the pump has
        shown that its immersion heater starts deeper - switching it on there, or holding deeper
        with it off (ImmersionStart) - what it has shown is the start.
        """
        factory = getattr(self.heat_pump_model, "immersion_start_dm", None)
        if factory is None:
            return None
        return self.immersion_start.degree_minutes(float(factory))

    @staticmethod
    def _forecast_horizon_for(thermal_model) -> float:
        """How far ahead the pre-heat layer must scan for this house.

        WEATHER_FORECAST_HORIZON is the FLOOR that every house gets. A thermal model may only
        EXTEND it, never shrink it: seeing further ahead costs a little early pre-heat, while
        seeing less far can cost the cold snap entirely.

        The layer scanned that fixed floor whatever the house was built of, and a concrete slab
        cannot see a slow slide inside it. A 15 C fall spread over two days shows only 3.8 C in any
        twelve hours - under WEATHER_FORECAST_DROP_THRESHOLD - so the pre-heat never fired, while
        the sudden plunge that DID trigger it is the case the pump's own curve already handles.
        UFH_CONCRETE_PREDICTION_HORIZON has said 24 hours all along; nothing could reach it.

        A model that cannot state a horizon gets the floor.
        """
        if thermal_model is None:
            return WEATHER_FORECAST_HORIZON
        try:
            horizon = float(thermal_model.get_prediction_horizon())
        except (AttributeError, TypeError, ValueError):
            return WEATHER_FORECAST_HORIZON
        return max(WEATHER_FORECAST_HORIZON, horizon)

    @staticmethod
    def _clamp_offset(offset: float) -> float:
        """Clamp an offset to the pump's valid range.

        This is the engine's single, unconditional bound. The adapter clamps again at
        write time as defence in depth, but it only does so inside its fractional
        accumulator branch - so before this existed, the unclamped float still reached
        the coordinator, the sensors, and the learning recorder.
        """
        return max(MIN_OFFSET, min(offset, MAX_OFFSET))

    def _aggregate_layers(self, layers: list[LayerDecision], starvation: float = 0.0) -> float:
        """Aggregate layer decisions into the final offset.

        SAFETY CONTRACT - the invariant this method exists to enforce:

            A cost layer (spot price, effect tariff) must NEVER reduce heating while
            the thermal-debt layer is actively recovering.

        Priority order:
            1. Safety layer            - indoor below min_temp_limit. Absolute.
            2. EMERGENCY tier - DM past DM_THRESHOLD_IMMERSION_LIMIT: the rest, floored at 0.
            3. Recovery tiers T1/T2/T3 - cost layers may MODERATE the response down to
                                         the tier's peak-aware offset, never reverse it.
            4. Remaining critical      - weight >= LAYER_WEIGHT_SAFETY, safety-biased tie-break.
            5. Weighted average        - everything else.

        Tiers are read from `EmergencyLayerDecision.tier`, never inferred from weights or
        offset magnitudes: damping mutates the offset, and a weight is a tuning knob, so
        inferring from either lets a retuned or damped tier fall through into the cost-layer
        override path.

        Args:
            layers: Layer decisions, as built by calculate_decision

        Returns:
            Final offset (°C), always within [MIN_OFFSET, MAX_OFFSET]
        """
        safety_layer = next((layer for layer in layers if layer.name == SAFETY_LAYER_NAME), None)
        emergency_layer = next(
            (layer for layer in layers if isinstance(layer, EmergencyLayerDecision)), None
        )

        # 1. Safety layer: indoor temperature below the absolute floor.
        if safety_layer is not None and safety_layer.weight >= LAYER_WEIGHT_SAFETY:
            return self._clamp_offset(safety_layer.offset)

        # 2. EMERGENCY tier: DM past the immersion limit. NO CUTS, and no raise of its own.
        # The compressor is flat out and the immersion heater is running: a cost or comfort cut
        # deepens a shortfall the pump is already paying for at COP 1, while a raise cannot add
        # compressor heat - it only drives DM down faster and steps the immersion heater up (F-124).
        # So the other layers decide and their verdict is floored at 0.
        if emergency_layer is not None and emergency_layer.tier == DM_TIER_EMERGENCY:
            others = [layer for layer in layers if layer is not emergency_layer]
            offset = max(self._aggregate_layers(others, starvation), 0.0)
            # Its end is reported in calculate_decision.
            begins = self._immersion_limit_report.seen(self._cycle, self._reports)
            (_LOGGER.warning if begins else _LOGGER.debug)(
                "Immersion-limit emergency: DM %.0f - no cuts, applying %.1f°C",
                emergency_layer.degree_minutes,
                offset,
            )
            return offset

        # 3. Recovery tiers (T1/T2/T3): thermal debt beyond the climate-aware warning
        # threshold. The emergency layer only reaches a recovery tier when the house is
        # NOT above tolerance (its "too warm" case returns tier OK first), so removing
        # heat here always deepens the debt.
        if emergency_layer is not None and emergency_layer.tier in DM_RECOVERY_TIERS:
            peak_aware_floor = DM_CRITICAL_PEAK_AWARE_OFFSETS[emergency_layer.tier]

            if self._has_critical_cost_layer(layers):
                # Peak-aware compromise: enough to stop DM worsening, small enough not to
                # grow the monthly peak. Selected by TIER, so a damped T3 still gets T3's
                # compromise rather than T1's.
                _LOGGER.debug(
                    "Peak-aware %s recovery: %.2f°C (critical cost layer active, DM %.0f)",
                    emergency_layer.tier,
                    peak_aware_floor,
                    emergency_layer.degree_minutes,
                )
                return self._clamp_offset(peak_aware_floor)

            # No critical cost layer: let the tier mix with the other layers, but never
            # below the tier's minimum recovery offset.
            weighted = self._weighted_average(layers)
            return self._clamp_offset(max(weighted, peak_aware_floor))

        # 4. Remaining critical layers (no thermal-debt recovery in progress).
        critical_layers = [layer for layer in layers if layer.weight >= LAYER_WEIGHT_SAFETY]
        if critical_layers:
            max_offset = max(layer.offset for layer in critical_layers)
            min_offset = min(layer.offset for layer in critical_layers)
            # Safety-biased tie-break: on equal magnitude prefer the HEATING vote.
            # (`>` here once returned the -10 price cut against the old +10 immersion-limit vote.)
            chosen = max_offset if abs(max_offset) >= abs(min_offset) else min_offset

            # A COST LAYER MAY COAST THE HOUSE WITHIN ITS COMFORT BAND. IT MAY NOT COAST IT OUT.
            # This step takes the critical layer's vote ALONE, so with a price layer at PEAK the
            # comfort layer never enters the sum and cost kept cutting heat into an already-cold
            # house until the hard floor fired three degrees later. Nothing else catches it: DM is
            # blind by construction (DM = integral(BT25 - S1), so lowering the curve lowers S1 and
            # DM *improves* as the house cools).
            #
            # So floor a cost reduction at the comfort layer's own demand, which is graduated by how
            # far out the house is. The floor is RAMPED in via `starvation`, not switched at a
            # threshold - a boolean there is bang-bang and chatters a Modbus write on every dither
            # of the indoor sensor; see _starvation_fraction.
            if chosen < 0 and starvation > 0.0 and self._all_critical_are_cost(critical_layers):
                comfort = next(
                    (layer for layer in layers if layer.name == COMFORT_LAYER_NAME), None
                )
                if comfort is not None and comfort.offset > chosen:
                    # `min` states the invariant AND keeps it exact: the floor stops the cut, it
                    # never becomes a heat source of its own. Without it, the blend at starvation
                    # 1.0 lands on 0.9000000000000004 rather than comfort's 0.9.
                    floored = min(comfort.offset, chosen + (comfort.offset - chosen) * starvation)
                    _LOGGER.debug(
                        "Cost layer asked for %.2f°C with the house %.0f%% of the way out of its "
                        "comfort band; floored at %.2f°C (comfort wants %.2f°C)",
                        chosen,
                        starvation * 100.0,
                        floored,
                        comfort.offset,
                    )
                    chosen = floored

            return self._clamp_offset(chosen)

        # 5. Weighted average of everything else.
        return self._clamp_offset(self._weighted_average(layers))

    def _starvation_fraction(self, nibe_state) -> float:
        """How far the house has been coasted out of its comfort band, from 0.0 to 1.0.

        THERE ARE TWO BANDS HERE, AND THE DIFFERENCE BETWEEN THEM IS THE RAMP.

            inner = target - tolerance_range     the cost layers' playground. Above this the
                                                 thermal battery runs free, which is the entire
                                                 point of the integration.
            outer = target - tolerance           the band the OWNER actually asked for. At this
                                                 point a cost layer has spent everything it was
                                                 lent and the comfort layer's demand is the floor.

        Between them the floor is blended, so the control law is continuous - NOT a boolean at
        `inner`, which is bang-bang on a temperature threshold: indoor 20.80 C giving -10.00 and
        20.79 C giving +0.01. A real indoor sensor dithers by more than a hundredth of a degree, so
        the house would sit on that boundary flipping the curve between its extremes, every flip a
        write to the pump.

        Abstains (0.0) when there is no valid indoor reading: without one this cannot be measured,
        and degree minutes are structurally blind to it - DM = integral(BT25 - S1), so lowering the
        curve lowers S1 and DM *improves* as the house gets colder.
        """
        if not getattr(nibe_state, "indoor_temp_valid", True):
            return 0.0

        inner = self.target_temp - self.tolerance_range
        outer = self.target_temp - self.tolerance

        if nibe_state.indoor_temp >= inner:
            return 0.0
        if nibe_state.indoor_temp <= outer or inner <= outer:
            return 1.0

        return (inner - nibe_state.indoor_temp) / (inner - outer)

    @staticmethod
    def _all_critical_are_cost(critical_layers: list[LayerDecision]) -> bool:
        """True when EVERY layer voting at critical weight is a cost layer.

        The floor in step 4 must not weaken a critical SAFETY or physics vote - only a vote that
        exists to save money. If anything other than cost is also critical, the tie-break already
        had a non-cost opinion to weigh and there is nothing to protect the house from.
        """
        return bool(critical_layers) and all(
            getattr(layer, "is_cost_layer", False) for layer in critical_layers
        )

    @staticmethod
    def _has_critical_cost_layer(layers: list[LayerDecision]) -> bool:
        """True if a cost layer (spot price or effect tariff) is voting at critical weight.

        Both the price layer (PEAK quarters) and the effect layer (at the monthly peak)
        promote themselves to LAYER_WEIGHT_SAFETY. Non-cost layers never set the flag, so
        `getattr` defaults them to False - the emergency and proactive layers use their own
        decision dataclasses and do not carry this field.
        """
        return any(
            getattr(layer, "is_cost_layer", False) and layer.weight >= LAYER_WEIGHT_SAFETY
            for layer in layers
        )

    @staticmethod
    def _weighted_average(layers: list[LayerDecision]) -> float:
        """Weighted average of all layer votes (0.0 when no layer is voting)."""
        total_weight = sum(layer.weight for layer in layers)
        if total_weight == 0:
            return 0.0
        return sum(layer.offset * layer.weight for layer in layers) / total_weight

    @staticmethod
    def _generate_reasoning(layers: list[LayerDecision], notes: list[str]) -> str:
        """The decision in words: what changed the offset after the vote, then the votes.

        The last note applied comes first, so the reasoning opens on what the pump gets; then each
        voting layer, heaviest first. The reasoning sensor fits Home Assistant's state limit by
        dropping whole entries from the end.

        Args:
            layers: The layers' decisions
            notes: What changed the offset after the vote, in the order it was applied

        Returns:
            The entries joined by REASONING_SEPARATOR
        """
        entries = [
            *reversed(notes),
            *(f"{layer.name} {describe_vote(layer)}" for layer in voting_layers(layers)),
        ]
        return REASONING_SEPARATOR.join(entries) if entries else "No optimization active"

    def _validate_power_consumption(
        self,
        current_power_kw: float,
        outdoor_temp: float,
    ) -> PowerValidationDict:
        """Validate current power against model expectations.

        Args:
            current_power_kw: Current electrical consumption (kW)
            outdoor_temp: Outdoor temperature (°C)

        Returns:
            Dict with validation status and warnings
        """
        if not self.heat_pump_model:
            return {"valid": True, "warning": None}

        min_power, _ = self.heat_pump_model.typical_electrical_range_kw
        max_heat = self.heat_pump_model.max_heat_output_kw

        # No pump draws more than the heat it makes, so all the heat of its compressor plus the
        # machine's own immersion heater, and a margin, is the machine's plausible ceiling. The power
        # range is not: a ground-source pump's rating points are at 50 Hz. Winter draw above it is
        # the heater doing its job - flagging that fired every five minutes all January, which
        # teaches the owner to ignore this channel. Only a reading the HARDWARE cannot produce is
        # worth a line, and a debug line: the configured power sensor is often the whole house
        # (the effect-tariff meter), where an oven or a car charger is above the ceiling too.
        immersion_kw = float(getattr(self.heat_pump_model, "immersion_heater_kw", 0.0) or 0.0)
        machine_ceiling = (max_heat + immersion_kw) * POWER_VALIDATION_MARGIN

        if current_power_kw > machine_ceiling:
            return {
                "valid": False,
                "warning": (
                    f"Power {current_power_kw:.1f}kW exceeds what a "
                    f"{self.heat_pump_model.model_name} can draw "
                    f"(it makes {max_heat:.1f}kW of heat + immersion {immersion_kw:.1f}kW). "
                    f"Check the sensor's unit and scaling."
                ),
            }

        # Check if unusually low (possible sensor issue)
        if current_power_kw < min_power * 0.5 and outdoor_temp < 0:
            return {
                "valid": True,
                "warning": f"Power {current_power_kw:.1f}kW below expected for {outdoor_temp:.1f}°C",
            }

        return {"valid": True, "warning": None}
