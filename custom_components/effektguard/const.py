"""Constants for EffektGuard integration."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

# Domain
DOMAIN: Final = "effektguard"

# Configuration keys
CONF_NIBE_ENTITY: Final = "nibe_entity"  # The pump's control, whatever its brand
CONF_BASE_ROOM_SETPOINT: Final = "base_room_setpoint"  # An IVT's room setting at offset 0
CONF_GESPOT_ENTITY: Final = "gespot_entity"
CONF_WEATHER_ENTITY: Final = "weather_entity"
CONF_DEGREE_MINUTES_ENTITY: Final = "degree_minutes_entity"  # Optional: NIBE degree minutes
CONF_POWER_SENSOR_ENTITY: Final = "power_sensor_entity"  # Optional: Power meter
CONF_DHW_TEMP_ENTITY: Final = "dhw_temp_entity"  # Optional: DHW top temperature sensor (BT7)
# Manual sensor overrides for setups where name-pattern discovery cannot work
# (generic Modbus YAML, renamed entities, nibe_heatpump with re-added entries).
# Issue #18: local Modbus/nibe_heatpump users need these; discovery is fallback only.
CONF_OUTDOOR_TEMP_ENTITY: Final = "outdoor_temp_entity"  # Optional: BT1 override
CONF_INDOOR_TEMP_ENTITY: Final = "indoor_temp_entity"  # Optional: BT50/room sensor override
CONF_SUPPLY_TEMP_ENTITY: Final = "supply_temp_entity"  # Optional: BT2/BT25/BT63 override
CONF_RETURN_TEMP_ENTITY: Final = "return_temp_entity"  # Optional: BT3 override
CONF_DHW_CHARGING_TEMP_ENTITY: Final = "dhw_charging_temp_entity"  # Optional: BT6 override
CONF_NIBE_TEMP_LUX_ENTITY: Final = "nibe_temp_lux_entity"  # Optional: switch.temporary_lux_50004
CONF_ADDITIONAL_INDOOR_SENSORS: Final = (
    "additional_indoor_sensors"  # Optional: List of extra temp sensors
)
CONF_INDOOR_TEMP_METHOD: Final = "indoor_temp_method"  # one of INDOOR_TEMP_METHODS
CONF_ENABLE_PRICE_OPTIMIZATION: Final = "enable_price_optimization"
CONF_ENABLE_PEAK_PROTECTION: Final = "enable_peak_protection"
CONF_ENABLE_WEATHER_PREDICTION: Final = "enable_weather_prediction"
CONF_ENABLE_HOT_WATER_OPTIMIZATION: Final = "enable_hot_water_optimization"
CONF_ENABLE_OPTIMIZATION: Final = "enable_optimization"  # Master enable switch
CONF_TOLERANCE: Final = "tolerance"
CONF_MIN_TEMP_LIMIT: Final = "min_temp_limit"
CONF_OPTIMIZATION_MODE: Final = "optimization_mode"
CONF_THERMAL_MASS: Final = "thermal_mass"
CONF_HEAT_PUMP_MODEL: Final = "heat_pump_model"

# Defaults
DEFAULT_TOLERANCE: Final = 0.5
DEFAULT_TARGET_TEMP: Final = 21.0
DEFAULT_INDOOR_TEMP: Final = 21.0  # Fallback when sensor unavailable
DEFAULT_THERMAL_MASS: Final = 1.0
DEFAULT_HEAT_PUMP_MODEL: Final = "nibe_f750"  # Most common model
DEFAULT_OPTIMIZATION_MODE: Final = "balanced"
DEFAULT_WEATHER_COMPENSATION_WEIGHT: Final = 0.49  # User-configurable weight (matches layer weight)
# How the room sensors (BT50 and any extra ones) become one indoor temperature.
#
# The median follows one sensor at a time: when a sensor in the middle moves, or one crosses the
# middle, the reading moves with it - the owner's nine sensors made it jump 0.3-0.6 °C with no room
# changing, and the comfort ramp turned each jump into -2..-5 °C on the offset. The interquartile
# mean drops the lowest and highest quarter of the sensors and averages the rest, so no single
# sensor moves it by more than a fraction of its own change, and an outlier room is still left out.
# On v0.7.0's 3.6 days in production (open-loop replay, every layer computed) it took the pump from
# 19.6 to 15.1 writes a day and from 8.1 to 6.2 reversals, at the same mean temperature (-0.02 °C).
INDOOR_TEMP_METHOD_INTERQUARTILE_MEAN: Final = "interquartile_mean"
INDOOR_TEMP_METHOD_MEDIAN: Final = "median"
INDOOR_TEMP_METHOD_AVERAGE: Final = "average"
INDOOR_TEMP_METHODS: Final = (
    INDOOR_TEMP_METHOD_INTERQUARTILE_MEAN,
    INDOOR_TEMP_METHOD_MEDIAN,
    INDOOR_TEMP_METHOD_AVERAGE,
)
DEFAULT_INDOOR_TEMP_METHOD: Final = INDOOR_TEMP_METHOD_INTERQUARTILE_MEAN
# The config entry version. Minor 2: the median the setup stored by default became the
# interquartile mean (async_migrate_entry). Minor 3: a new setup has stored files of its own. An
# older entry stays at 2, which says that its files are the ones that all setups shared.
CONFIG_ENTRY_VERSION: Final = 1
CONFIG_ENTRY_MINOR_VERSION: Final = 3
INTERQUARTILE_MEAN_MINOR_VERSION: Final = 2
SHARED_FILES_MINOR_VERSIONS: Final = (1, 2)
# The share of sensors the interquartile mean drops at EACH end, rounded down: none of three, one of
# four to seven, two of the owner's nine.
INDOOR_SENSOR_TRIM_FRACTION: Final = 0.25
DEFAULT_DHW_TARGET_TEMP: Final = 50.0  # °C - Default DHW target temperature
DEFAULT_DHW_MORNING_HOUR: Final = 7  # Default morning DHW availability hour (07:00)
DEFAULT_DHW_EVENING_HOUR: Final = 18  # Default evening DHW availability hour (18:00)

# Climate entity temperature limits (displayed in UI).
# The minimum follows the safety floor (EffektGuardClimate.min_temp): a setpoint the safety layer
# answers with an emergency is not a setpoint (audit F-085).
MAX_INDOOR_TEMP: Final = 25.0  # °C - maximum settable temperature
TEMP_STEP: Final = 0.5  # °C - temperature adjustment step

# Daytime/Nighttime boundaries (Swedish effect tariff periods)
# Swedish Effektavgift uses different weights for day vs night peaks
# Daytime: Full effect tariff weight, higher prices typical
# Nighttime: 50% effect tariff weight, lower prices typical
DAYTIME_START_HOUR: Final = 6  # 06:00 - daytime starts
DAYTIME_END_HOUR: Final = 22  # 22:00 - daytime ends (nighttime 22:00-06:00)

# Swedish effect tariffs weight night quarters at half. This was a bare 0.5 in two places in
# effect_layer, and the fact that it is a WEIGHTING rather than a power was easy to lose sight of:
# the coordinator fed the savings baseline an unweighted peak and compared it against a weighted
# one, so a single night quarter reported 150 SEK/month of "savings" that were nothing but this
# number. Anything compared against a monthly peak has to be put through effective_tariff_power_kw.
NIGHT_TARIFF_WEIGHT: Final = 0.5

# Optimization modes for climate entity presets
OPTIMIZATION_MODE_COMFORT: Final = "comfort"  # Minimize deviation, accept higher costs
OPTIMIZATION_MODE_BALANCED: Final = "balanced"  # Balance comfort and savings
OPTIMIZATION_MODE_SAVINGS: Final = "savings"  # Maximize savings, wider tolerance


@dataclass(frozen=True)
class OptimizationModeConfig:
    """Configuration for each optimization mode.

    Defines how each mode affects the optimization behavior:
    - dead_zone: Temperature band around target where no action is taken
    - comfort_weight_multiplier: Scales comfort layer influence (higher = comfort wins more)
    - price_tolerance_multiplier: Scales price layer effect (higher = more aggressive)
    - preheat_overshoot_allowed: How much overshoot to accept during pre-heating (°C)
    - room_floor_below_target: How far below the target the room may go before the mode buys
      heat for it - the degree-minute ladder's raises and the pump's immersion heater (°C).
      The safety floor is the lowest it goes
    """

    dead_zone: float  # °C - no action within this range
    comfort_weight_multiplier: float  # Scales comfort layer weight
    price_tolerance_multiplier: float  # Scales price layer tolerance factor
    preheat_overshoot_allowed: float  # °C - acceptable overshoot during cheap pre-heat
    room_floor_below_target: float  # °C - the room's floor, below the target


# Mode configurations - these define the behavior philosophy
# Comfort: Rock-solid temperature, price is secondary
# Balanced: Smart trade-offs between comfort and savings
# Savings: Maximum savings, temperature can drift more
#
# The room's floor is the owner's decision of 2026-10-29: comfort "should always try to be AT the
# set degree" (above is fine), balanced sits "like 0.2 degrees" below it to save more, and savings
# "is allowed to cut below the set degree within reasonable limits" - the owner asked whether 1-2 C
# is reasonable. A degree for savings, closed loop on the owner's F750 + slab, four plant fits, Oct
# 18 - Apr 30, per season: the room 0.76 C above the 21 C target on average, 30.5 hours below 20.5
# C, at its coldest 19.6 C (the immersion guard reading the start the pump has shown, THE IMMERSION
# START; on the F750 profile's factory -700, 0.62 C, 103 hours and 18.7 C).
MODE_CONFIGS: Final[dict[str, OptimizationModeConfig]] = {
    OPTIMIZATION_MODE_COMFORT: OptimizationModeConfig(
        dead_zone=0.1,  # Tighter: react faster to any deviation
        comfort_weight_multiplier=1.3,  # Comfort layer wins more often
        price_tolerance_multiplier=0.7,  # Reduce price layer effect
        preheat_overshoot_allowed=0.3,  # Minimal overshoot accepted
        room_floor_below_target=0.0,  # At the target
    ),
    OPTIMIZATION_MODE_BALANCED: OptimizationModeConfig(
        dead_zone=0.2,  # Standard dead zone
        comfort_weight_multiplier=1.0,  # Normal comfort influence
        price_tolerance_multiplier=1.0,  # Normal price effect
        preheat_overshoot_allowed=0.5,  # Moderate overshoot OK
        room_floor_below_target=0.2,  # A little below, to save more
    ),
    OPTIMIZATION_MODE_SAVINGS: OptimizationModeConfig(
        dead_zone=0.3,  # Wider: ignore small deviations
        comfort_weight_multiplier=0.7,  # Price wins more often
        price_tolerance_multiplier=1.3,  # Amplify price effect
        preheat_overshoot_allowed=1.0,  # Accept more overshoot for savings
        room_floor_below_target=1.0,  # A degree below
    ),
}


# Config keys for internal use
CONF_TARGET_INDOOR_TEMP: Final = "target_indoor_temp"
CONF_AWAY: Final = "away"  # the AWAY preset is on
AWAY_SETBACK: Final = 3.0  # °C the AWAY preset holds below the target

# Limits
MIN_OFFSET: Final = -10.0
MAX_OFFSET: Final = 10.0
MIN_TEMP_LIMIT: Final = 18.0  # °C - the safety floor, unless the owner set a lower one
MIN_TEMP_LIMIT_LOWEST: Final = 15.0  # °C - the lowest floor the options offer. Policy, not sourced.

# Power-reading plausibility. The margin covers startup/defrost transients above the
# machine's compressor-plus-immersion ceiling before a reading is called implausible.
POWER_VALIDATION_MARGIN: Final = 1.2

# Service call rate limiting (boost, DHW, general)
HEATING_BOOST_COOLDOWN_MINUTES: Final = 45  # Space heating boost cooldown
DHW_BOOST_COOLDOWN_MINUTES: Final = 60  # DHW boost cooldown

# boost_dhw duration window. EffektGuard itself ends the boost when it expires; NIBE's own
# temporary-lux timeout (~3 h one-shot on the F-series) still applies underneath, which is why
# the ceiling matches it.
DHW_BOOST_DEFAULT_DURATION_MINUTES: Final = 90
DHW_BOOST_MIN_DURATION_MINUTES: Final = 30
DHW_BOOST_MAX_DURATION_MINUTES: Final = 180
# EffektGuard starts its own hot-water boost at least this long after the last start, its own or a
# boost_dhw call's (that service keeps DHW_BOOST_COOLDOWN_MINUTES between its own calls). A stop
# does not restart the hour: on 18 and 20 November 2026 the hour from a stop at 20:00 and at 20:05
# kept the owner's tank from a top-up while it ran empty before the 21:00 set hour. The owner's
# choice, 2026-11-22.
DHW_CONTROL_MIN_INTERVAL_MINUTES: Final = 60
# The shortest hot-water boost EffektGuard runs: it does not start one the tank would finish sooner,
# unless the tank is below DHW_SAFETY_MIN or the scheduled window tops it up,
# and only safety ends one sooner. Each boost runs the compressor near full speed, and short runs
# wear the pump; 19 of the 52 temporary-lux runs on the owner's F750, 8-21 October 2026, lasted
# under 11 minutes (production history). The owner's choice, 2026-10-23.
DHW_MIN_RUN_MINUTES: Final = 15
SERVICE_RATE_LIMIT_MINUTES: Final = 5  # General service call cooldown

# DHW/Weather layer cooldown (Dec 19, 2025)
# After DHW heating stops, flow temperature remains elevated for a LONG time:
# - 20:25 (DHW stop): 55.4°C
# - 20:30 (+5 min): 48.3°C
# - 20:55 (+30 min): 46.3°C
# - 21:30 (+65 min): 44.3°C
# - 22:30 (+125 min): 41.8°C (still elevated!)
#
# The weather layer optimal flow at 8°C outdoor is ~26.6°C. Flow temp never
# reaches optimal even after 2 hours! When flow is much higher, weather layer
# sees huge "error" and recommends large negative offset.
#
# Skip weather layer for 30 minutes after DHW stops. This prevents the
# immediate volatility spike we saw at 20:30 (-3.75 → -5.24°C) and gives
# the system time to stabilize in space heating mode.
#
# TODO: Consider temperature-based cooldown instead (skip if flow > optimal + X°C).
# More adaptive but tricky to tune - with 10°C threshold it skips for 2+ hours.
# Time-based is simpler and catches the immediate spike which is the main issue.
DHW_WEATHER_COOLDOWN_MINUTES: Final = 30

# Between the entries of the decision's reasoning. Home Assistant shows a state on one line: a line
# break, even U+2028, renders as a space (bench, HA 2026.10), so the entries need a separator that
# reads. The reasoning sensor's `layers` attribute lists the votes one per line.
REASONING_SEPARATOR: Final = " · "

# Decision engine layer weights
# Source: User feedback and optimization tuning (Oct 2025)
# Philosophy: "Charge heat when cheap, without peaking the peak"
LAYER_WEIGHT_SAFETY: Final = 1.0  # Absolute priority (temp limits)
LAYER_WEIGHT_PRICE: Final = 0.8  # Strong influence - balanced with other layers (Nov 27, 2025)
LAYER_WEIGHT_PROACTIVE_MIN: Final = 0.3  # Minimum proactive weight
LAYER_WEIGHT_PREDICTION: Final = 0.65  # Prediction layer weight
LAYER_WEIGHT_COMFORT_MIN: Final = 0.2  # Minimum comfort weight
LAYER_WEIGHT_COMFORT_MAX: Final = (
    0.5  # Weight of the comfort layer's too-cold boost (comfort_layer.py)
)

LAYER_WEIGHT_COMFORT_CRITICAL: Final = 1.0  # A full overshoot coast wins outright (as safety)

# Effect tariff / Peak protection layer weights and offsets
# Oct 19, 2025: Increased weights to make peak protection more decisive
# Peak costs (effect tariff) are monthly charges that accumulate - worth protecting
EFFECT_WEIGHT_CRITICAL: Final = 1.0  # Already at peak - immediate action
EFFECT_WEIGHT_PREDICTIVE: Final = 0.85  # Will approach peak (<1kW margin) - act NOW
EFFECT_WEIGHT_WARNING_RISING: Final = 0.75  # Close to peak + demand rising
EFFECT_WEIGHT_WARNING_STABLE: Final = 0.65  # Close to peak + demand stable/falling
EFFECT_OFFSET_CRITICAL: Final = -3.0  # Aggressive reduction at power peak
EFFECT_OFFSET_PREDICTIVE: Final = -1.5  # Moderate reduction before peak
EFFECT_OFFSET_WARNING_RISING: Final = -1.0  # Gentle reduction near peak
EFFECT_OFFSET_WARNING_STABLE: Final = -0.5  # Light reduction near peak
EFFECT_MARGIN_PREDICTIVE: Final = 1.0  # kW margin threshold for predictive action

# Effect layer predictive power thresholds (Oct 19, 2025)
# Predicts future power demand based on thermal trend rate
# Adds predicted power increase to current demand for peak protection decisions
EFFECT_PREDICTIVE_RAPID_COOLING_THRESHOLD: Final = -0.4  # °C/h rapid cooling
EFFECT_PREDICTIVE_RAPID_COOLING_INCREASE: Final = 1.5  # kW predicted increase
EFFECT_PREDICTIVE_MODERATE_COOLING_INCREASE: Final = 0.5  # kW predicted increase
EFFECT_PREDICTIVE_WARMING_DECREASE: Final = -0.5  # kW predicted decrease

# Weather compensation deferral (Conservative strategy)
# Reduce weather comp weight when thermal debt exists, allowing thermal reality
# (DM + comfort + proactive) to override outdoor temperature optimization.
#
# The deferral is a FRACTION OF THE OWNER'S CONFIGURED WEIGHT that is retained, and the
# RETAIN_* constants below are derived from the weights a default install lands on, so the
# numbers an owner may already have tuned against are preserved exactly.
#
# The behaviour was correct; the EXPRESSION of it was not. weather_layer computed
#
#     defer_factor = WEATHER_COMP_DEFER_WEIGHT_X / DEFAULT_WEATHER_COMPENSATION_WEIGHT
#
# which is a fraction reconstructed by dividing one tuning constant by another, in a layer
# that then multiplied it by a third. Reading it, two of us concluded it cancelled the
# owner's own weight - it does not, it scales it - and that is reason enough to state the
# fraction directly instead of making every reader re-derive it.
#
# The DM comments also contradicted the weight comments four lines below them: -200 was
# annotated "18% reduction" against a constant annotated "16% reduction from 0.49", and
# -300 said 29% against 27%. The arithmetic below is now the single statement of it.
WEATHER_COMP_DEFER_DM_LIGHT: Final = -150  # Start reducing influence
WEATHER_COMP_DEFER_DM_MODERATE: Final = -200  # Clear thermal priority
WEATHER_COMP_DEFER_DM_SIGNIFICANT: Final = -300  # Strong reduction
WEATHER_COMP_DEFER_DM_CRITICAL: Final = -400  # Minimal weather comp influence

# The weight a DEFAULT install (DEFAULT_WEATHER_COMPENSATION_WEIGHT) ends up at per tier.
# Kept because these are the numbers the tiers were tuned to produce, and PUBLIC because
# find_duplicate_constants.py matches `^[A-Z][A-Z0-9_]*: Final`: a leading underscore here
# hid four tuning values from the repo's own duplicate and dead-constant checker. The
# RETAIN_* values below derive from them, so the checker counts them as building blocks.
WEATHER_COMP_DEFER_DEFAULT_WEIGHT_LIGHT: Final = 0.45
WEATHER_COMP_DEFER_DEFAULT_WEIGHT_MODERATE: Final = 0.41
WEATHER_COMP_DEFER_DEFAULT_WEIGHT_SIGNIFICANT: Final = 0.36
WEATHER_COMP_DEFER_DEFAULT_WEIGHT_CRITICAL: Final = 0.30

# Derived, not rounded: a hand-rounded 0.61 would quietly retune every install by ~0.2%.
WEATHER_COMP_DEFER_RETAIN_LIGHT: Final = (
    WEATHER_COMP_DEFER_DEFAULT_WEIGHT_LIGHT / DEFAULT_WEATHER_COMPENSATION_WEIGHT
)  # keep 91.8% of the owner's weight
WEATHER_COMP_DEFER_RETAIN_MODERATE: Final = (
    WEATHER_COMP_DEFER_DEFAULT_WEIGHT_MODERATE / DEFAULT_WEATHER_COMPENSATION_WEIGHT
)  # keep 83.7%
WEATHER_COMP_DEFER_RETAIN_SIGNIFICANT: Final = (
    WEATHER_COMP_DEFER_DEFAULT_WEIGHT_SIGNIFICANT / DEFAULT_WEATHER_COMPENSATION_WEIGHT
)  # keep 73.5%
WEATHER_COMP_DEFER_RETAIN_CRITICAL: Final = (
    WEATHER_COMP_DEFER_DEFAULT_WEIGHT_CRITICAL / DEFAULT_WEATHER_COMPENSATION_WEIGHT
)  # keep 61.2%

# Climate Zone Winter Baselines (Oct 19, 2025 - SMHI Climate Normals 1991-2020)
# These represent Jan-Feb average temperatures for each climate zone
# Used as baseline for seasonal adjustment calculations in weather_learning.py
# Source: SMHI Climate Normals 1991-2020 from representative Swedish stations
#
# Formula: typical_temp = winter_avg_low + seasonal_adjustment
#
# IMPORTANT: These are NOT "coldest possible temperatures" but JAN-FEB AVERAGES
# that serve as the baseline for seasonal temperature predictions.
#
CLIMATE_ZONE_EXTREME_COLD_WINTER_AVG: Final = -20.0  # Conservative (SMHI Kiruna: -13.1°C)
CLIMATE_ZONE_VERY_COLD_WINTER_AVG: Final = -12.0  # SMHI Arvidsjaur Jan-Feb: -12.3°C
CLIMATE_ZONE_COLD_WINTER_AVG: Final = -8.0  # SMHI Östersund Jan-Feb: -7.8°C
CLIMATE_ZONE_MODERATE_COLD_WINTER_AVG: Final = -1.0  # SMHI Stockholm Jan-Feb: -1.1°C
CLIMATE_ZONE_STANDARD_WINTER_AVG: Final = 0.0  # SMHI Southern Sweden Jan-Feb: -0.2°C

# Safety thresholds - Degree Minutes (DM) / Gradminuter (GM)
# Based on real-world validation in Nordic conditions
#
# DM -1500 is safe operating limit across all Nordic climate zones.
# Validated in real-world Swedish conditions: -30°C to +5°C temperature range.
#
# CLIMATE-AWARE DESIGN:
# Climate zone module (climate_zones.py) provides context-aware DM thresholds that
# automatically adapt from Arctic (-30°C) to Mild (5°C) climates without configuration.
# No hardcoded temperature bands - uses latitude-based climate zones with outdoor temp adjustment.
#
DM_THRESHOLD_START: Final = -60  # Normal compressor start (NIBE standard)
DM_THRESHOLD_IMMERSION_LIMIT: Final = -1500  # Immersion limit (prevent expensive immersion heat)

# How far the EXPECTED degree-minute band must stay clear of the absolute floor above: a house whose
# "normal" range reached the emergency trigger would be normal and in danger at once (audit F-076).
DM_NORMAL_MIN_BUFFER: Final = 100  # DM - the shallow end of "normal" stays this clear of the floor
DM_WARNING_BUFFER: Final = 50  # DM - normal_max and warning stay this clear of it

# Multi-tier CRITICAL thermal debt intervention (Oct 19, 2025 - Climate-Aware)
# Philosophy: Progressive escalation based on climate-aware WARNING threshold
# Tiers calculated dynamically as: WARNING + margin (adapts to climate zone)
# User preference: "DM max -800" → T1 triggers at climate-appropriate threshold
#
# Example climate-aware tier activation:
# - Paris (WARNING -350):     T1=-350,  T2=-550,  T3=-750
# - Stockholm (WARNING -700): T1=-700,  T2=-900,  T3=-1100
# - Kiruna (WARNING -1200):   T1=-1200, T2=-1400, T3=-1450 (capped)
#
# Prevents false positives in Arctic climates while maintaining safety in mild climates.
DM_CRITICAL_T1_MARGIN: Final = (
    0  # Tier 1: At WARNING threshold (climate-aware) - early aggressive intervention
)
DM_CRITICAL_T1_OFFSET: Final = 4.0  # Strong early boost (prevent DM spiral, avoid hours of high Hz)
DM_CRITICAL_T1_WEIGHT: Final = 0.65  # Below price (0.8) - allows price/comfort override
DM_CRITICAL_T2_MARGIN: Final = 200  # Tier 2: WARNING + 200 DM beyond
DM_CRITICAL_T2_OFFSET: Final = 7.0  # Very strong boost (decisive recovery before T3)
DM_CRITICAL_T2_WEIGHT: Final = 0.81  # Slightly above Price (0.8) - ensures recovery if cold
DM_CRITICAL_T3_MARGIN: Final = 400  # Tier 3: WARNING + 400 DM beyond (capped at -1450)
DM_CRITICAL_T3_OFFSET: Final = 8.5  # Maximum emergency boost (prevent hours of full Hz operation)
DM_CRITICAL_T3_WEIGHT: Final = 0.91  # Strong dominance over Price (0.8)
DM_CRITICAL_T3_MAX: Final = -1450  # Safety cap: 50 DM margin from absolute max (-1500)

# Peak-aware emergency mode minimal offsets (Oct 19, 2025)
# When CRITICAL tiers are active during peak hours, use reduced offsets to prevent
# DM worsening while minimizing peak creation. Escalates with thermal debt severity.
DM_CRITICAL_T1_PEAK_AWARE_OFFSET: Final = 0.5  # T1 minimal: Just enough to stabilize
DM_CRITICAL_T2_PEAK_AWARE_OFFSET: Final = 0.75  # T2 minimal: Moderate escalation
DM_CRITICAL_T3_PEAK_AWARE_OFFSET: Final = 1.0  # T3 minimal: Aggressive recovery needed

# Emergency tier identifiers (see thermal_layer.EmergencyLayerDecision.tier)
#
# SAFETY DISPATCH MUST KEY ON THESE NAMES - never on a layer's weight or on the
# magnitude of its offset. Both are unreliable discriminators:
#   - The offset returned by a tier has already passed through thermal-recovery
#     damping, the anti-windup cap, and the volatile-boost skip, so a damped T3 can
#     emerge smaller than an undamped T1.
#   - A weight is a tuning parameter. Retuning DM_CRITICAL_T2_WEIGHT (0.85 -> 0.81)
#     silently moved T2 below a hardcoded `weight >= 0.85` gate, which dropped T2
#     recovery into the cost-layer override path and produced a -3.0 C heat REDUCTION
#     at deep thermal debt.
DM_TIER_EMERGENCY: Final = "EMERGENCY"  # DM <= DM_THRESHOLD_IMMERSION_LIMIT (absolute priority)
DM_RECOVERY_TIERS: Final[frozenset[str]] = frozenset({"T1", "T2", "T3"})

# Minimal offsets applied when a recovery tier coincides with a CRITICAL cost layer
# (effect tariff at the monthly peak, or a PEAK spot-price quarter). Large enough to
# stop DM worsening, small enough not to grow the monthly peak. Keyed by tier name so
# that damping cannot change which tier's compromise is selected.
DM_CRITICAL_PEAK_AWARE_OFFSETS: Final[dict[str, float]] = {
    "T1": DM_CRITICAL_T1_PEAK_AWARE_OFFSET,
    "T2": DM_CRITICAL_T2_PEAK_AWARE_OFFSET,
    "T3": DM_CRITICAL_T3_PEAK_AWARE_OFFSET,
}

# Thermal Recovery Damping - General (Oct 20, 2025)
# Prevent concrete slab thermal overshoot when solar gain naturally warms house during recovery
# Applies to ALL recovery tiers (T1, T2, T3, WARNING) when warming detected
#
# Scenario: Emergency recovery active at night → morning sun → rapid indoor warming
# Without damping: High offset continues → concrete slab stores excess heat → +2-3°C overshoot
# With damping: Detect warming trend → reduce offset → concrete slab doesn't overheat
#
# Philosophy: Let solar gain do the work during recovery, reduce artificial heating boost
THERMAL_RECOVERY_WARMING_THRESHOLD: Final = (
    0.3  # Indoor warming rate (°C/h) to trigger damping (significant solar gain)
)
THERMAL_RECOVERY_DAMPING_FACTOR: Final = (
    0.6  # Standard damping multiplier (0.6 = reduce to 60% when warming)
)
THERMAL_RECOVERY_RAPID_FACTOR: Final = (
    0.4  # Stronger damping for rapid warming >0.5°C/h (0.4 = reduce to 40%)
)
THERMAL_RECOVERY_RAPID_THRESHOLD: Final = 0.5  # Rapid warming threshold (°C/h)
THERMAL_RECOVERY_OUTDOOR_DROPPING_THRESHOLD: Final = (
    -0.5  # Outdoor cooling rate (°C/h) that blocks damping (safety: fighting cold spell)
)
THERMAL_RECOVERY_MIN_CONFIDENCE: Final = (
    0.4  # Minimum trend confidence to apply damping (0.4 = ~1 hour of data)
)
THERMAL_RECOVERY_FORECAST_HORIZON: Final = (
    6.0  # Hours to check forecast for cold weather (blocks damping if cold coming)
)
THERMAL_RECOVERY_FORECAST_DROP_THRESHOLD: Final = (
    -2.0  # Temperature drop (°C) that blocks damping (significant cold incoming)
)

# Tier-specific minimum offsets after damping (safety floors)
# Each tier has appropriate minimum to maintain recovery progress
THERMAL_RECOVERY_T1_MIN_OFFSET: Final = 1.0  # T1 damped minimum (moderate recovery)
THERMAL_RECOVERY_T2_MIN_OFFSET: Final = 1.5  # T2 damped minimum (strong recovery)
THERMAL_RECOVERY_T3_MIN_OFFSET: Final = 2.0  # T3 damped minimum (critical - needs more boost)

# ============================================================================
# Anti-Windup Protection (Dec 9, 2025)
# ============================================================================
# Description:
#   Prevents DM oscillation caused by "chasing" thermal debt in UFH systems.
#   When offset is positive (adding heat), DM goes MORE negative initially
#   because S1 target rises but BT25 (actual) takes hours to catch up.
#
# Problem (Classic Integral Windup):
#   1. DM at -300 → System applies +2°C offset
#   2. S1 target jumps up immediately
#   3. BT25 takes 3-6 hours to catch up (concrete slab thermal lag)
#   4. DM drops to -500 (gap is now bigger!) → "Not working, add more!"
#   5. Offset raised to +3°C → DM drops to -700 (even worse!)
#   6. Eventually heat reaches slab, BT25 overshoots S1
#   7. DM swings to +100 (positive overshoot)
#   8. System backs off → cycle repeats
#
# Solution (Anti-Windup Logic):
#   If DM is dropping WHILE current_offset is already positive:
#   → Heat is "in transit" through the thermal mass
#   → DON'T escalate offset further - wait for heat to arrive
#   → Cap offset at current level until DM stabilizes or improves
#
# Key Insight:
#   Raising offset doesn't fix DM immediately - it makes DM WORSE temporarily!
#   Correct behavior: Set reasonable offset and WAIT for thermal lag.
#
# All parameters below are DERIVED from existing constants, not static values.
# This ensures consistency across the codebase and adapts to configuration.
#
# Reference:
#   - Wikipedia: Integral Windup
#   - Thermal mass buffers: DM_THERMAL_MASS_BUFFER_* (1.0 to 1.3)
#   - Update interval: UPDATE_INTERVAL_MINUTES (5 min default)
# ============================================================================

# DM drop rate threshold to detect "dropping while heating"
#
# Math derivation:
#   DM = ∫(BT25 - S1) dt, accumulated in °C·minutes
#   When offset is raised by X°C, S1 target rises immediately
#   But BT25 (actual flow) takes hours to catch up (thermal lag)
#   During lag: gap ≈ X°C → DM drops at X × 60 = X·60 DM/hour
#
#   Example: +2°C offset raise → gap ~2°C → DM drops ~120 DM/hour
#   Example: +1°C offset raise → gap ~1°C → DM drops ~60 DM/hour
#
# Threshold: -50 DM/hour = ~0.8°C sustained gap = clear "heat in transit" signal
# Lowered from -60 to -50 (Dec 18, 2025) to catch borderline cases where
# heat is clearly in transit but rate is just above threshold.
# This avoids false positives from normal ±0.3°C fluctuations (~18 DM/h)
#
# Reference: NIBE DM formula from F750 Service Manual Menu 4.9.3
ANTI_WINDUP_DM_DROPPING_RATE: Final = -50.0  # DM/hour (≈0.8°C gap between S1 and BT25)

# The window over which a fall in DM is judged. The anti-windup (EmergencyLayer) scales it by the
# thermal-mass buffer - 30 min for radiators, 35 for timber, 40 for concrete; CompressorSaturation
# also takes the compressor frequency's median over it.
DM_RATE_WINDOW_MINUTES: Final = 30

# Minimum samples needed to calculate reliable DM trend
# At least 15 minutes of data (3 samples at 5-min intervals)
ANTI_WINDUP_MIN_SAMPLES: Final = 3
ANTI_WINDUP_MIN_SPAN_MINUTES: Final = 3  # readings closer together than this give no rate

# Minimum positive offset to trigger anti-windup check
# Below this, we're not actively pushing recovery hard enough to cause windup
ANTI_WINDUP_MIN_POSITIVE_OFFSET: Final = 0.5  # Offset must be at least +0.5°C

# When anti-windup is active, cap offset at this fraction of current offset
# This allows some recovery but prevents escalation

# Anti-windup cooldown period (Jan 2026 DM spiral analysis)
# After anti-windup prevents an offset raise, wait this long before trying again.
# Gives pump time to stabilize at achievable targets.
# Problem: Raising offset when DM is dropping makes DM drop FASTER (S1 increases but BT25 can't catch up).
# Solution: Prevent the raise AND wait before retrying to avoid oscillation.
ANTI_WINDUP_COOLDOWN_MINUTES: Final = 30

# Anti-windup active offset REDUCTION (Jan 2026 enhancement)
# When DM is dropping severely despite positive offset, actively REDUCE offset
# to give the pump achievable targets. Reduction is proportional to spiral severity.
#
# Based on debug.log analysis showing spirals from -53/h (mild) to -456/h (severe):
#   -50 to -100/h: Mild spiral - just prevent raise (existing behavior)
#   -100/h and worse: Active reduction needed
#
# Reduction formula: reduction = 1.0°C × (|dm_rate| / 100)
#   -100/h: reduce by 1.0°C
#   -200/h: reduce by 2.0°C
#   -300/h: reduce by 3.0°C
#   -400/h: reduce by 4.0°C
#   -456/h (observed max): reduce by 4.6°C
ANTI_WINDUP_REDUCTION_THRESHOLD: Final = -100.0  # DM/h - start reducing when spiral this bad
ANTI_WINDUP_REDUCTION_RATE_DIVISOR: Final = 100.0  # DM/h - divisor for proportional reduction
ANTI_WINDUP_REDUCTION_MULTIPLIER: Final = 1.0  # °C per unit of (|dm_rate| / divisor)

# Anti-windup causation window (Jan 2026 enhancement)
# Only trigger anti-windup if we raised offset recently.
# If offset has been stable for longer than this, DM drop is likely environmental
# (e.g., forecasted cold snap arrived), not a self-induced spiral.
# 90 min = long enough to see effect of raise, short enough to allow weather response.
ANTI_WINDUP_CAUSATION_WINDOW_MINUTES: Final = 90

# ============================================================================
# Thermal Mass Buffer Multipliers (DM Threshold Adjustment)
# ============================================================================
# A slow house must start recovering sooner: what its degree minutes do now reaches the room hours
# later, past a sunset or a wrong forecast (v0.1.0 let a slab reach DM -700 in the sun, and the room
# fell 1.5 °C at sunset). So apply_thermal_mass_buffer DIVIDES the normal range and the warning
# threshold by these; the -1500 limit stays. Stockholm at 10 °C outside, warning: radiators -340,
# timber -296, concrete -262. ASSUMED values.

DM_THERMAL_MASS_BUFFER_CONCRETE: Final = 1.3  # 6-12h lag
DM_THERMAL_MASS_BUFFER_TIMBER: Final = 1.15  # 2-4h lag
DM_THERMAL_MASS_BUFFER_RADIATOR: Final = 1.0  # <1h lag

# Heating type inference from thermal_mass setting
# Used when heating_type is not explicitly configured
# Maps user's thermal_mass slider value to appropriate heating system type
THERMAL_MASS_CONCRETE_UFH_THRESHOLD: Final = 1.5  # >= 1.5 = concrete underfloor heating
THERMAL_MASS_TIMBER_UFH_THRESHOLD: Final = 1.2  # >= 1.2 = timber underfloor heating
# Below 1.2 defaults to radiator heating

# THE INNER BAND: how much of the owner's tolerance (in DEGREES) a cost layer may spend freely.
#
# An owner who asks for +/-0.5 C gets an INNER band of +/-0.2 C inside which the spot and effect
# layers may coast the house around for free - the thermal battery - and a ramp out to the +/-0.5 C
# they actually asked for, across which the comfort layer progressively takes the floor back.
# See DecisionEngine._starvation_fraction.
TOLERANCE_RANGE_MULTIPLIER: Final = 0.4  # of the owner's tolerance: 0.5 C -> a 0.2 C free band

# Safety layer emergency offsets (Oct 19, 2025)
# Used for extreme temperature deviations and absolute DM maximum
SAFETY_EMERGENCY_OFFSET: Final = MAX_OFFSET  # Emergency temperature correction (too cold/hot)

# The WARNING and CAUTION tiers that these constants configured are GONE, and so are they.
# Both branches sat after T1 in EmergencyLayer and neither could execute: T1 triggers at
# `warning - DM_CRITICAL_T1_MARGIN` with the margin at 0, and every climate zone defines
# dm_normal_range[1] == dm_warning_threshold. The graduated response they were meant to give
# is what PROACTIVE_ZONE1..5 below actually deliver, reachably.

# Proactive layer zone thresholds (Oct 19, 2025)
# Five-zone system based on percentage of climate-aware expected DM thresholds
# Prevents thermal debt accumulation before reaching WARNING thresholds
#
# DESIGN: All proactive zones trigger BEFORE warning threshold!
# Z1-Z5 are PREVENTION layers. T1-T3 are RECOVERY layers (after warning).
#
# WHY ZONE 5 WAS UNREACHABLE (kept as a comment: it was a module-level string bound to a
# name nothing read, which is dead code however useful the words are).
# Zone 5 was unreachable for the whole life of this project, in every release and every climate zone.
#
# Its band is `warning < DM <= zone5_threshold`, and the percent below was 1.00 - so zone5_threshold
# came out at exactly `normal_max`. Every climate zone ALSO sets `dm_warning_threshold` to exactly the
# deep end of `dm_normal_range`, so `warning == normal_max == zone5_threshold` and the band read
# `-740 < DM <= -740`: the empty set. Both ends were the same number, and the same temperature
# adjustment is added to both, so they could never separate.
#
# 1.00 is the one value that gives this rung no step to stand on, and it contradicts the DESIGN note
# directly above: Z1-Z5 trigger BEFORE the warning threshold, so Z5's boundary must sit strictly before
# it. 0.875 splits the old Z4 band in half and hands the deeper half to Z5 - the ladder regains the
# +3.0 rung it was built with, and no threshold that governs when RECOVERY starts moves at all.

PROACTIVE_ZONE1_THRESHOLD_PERCENT: Final = 0.02  # 2% of normal max (ultra-early warning, Jan 2026)
PROACTIVE_ZONE2_THRESHOLD_PERCENT: Final = 0.30  # 30% of normal max (moderate)
PROACTIVE_ZONE3_THRESHOLD_PERCENT: Final = 0.50  # 50% of normal max (significant)
PROACTIVE_ZONE4_THRESHOLD_PERCENT: Final = 0.75  # 75% of normal max (strong)
PROACTIVE_ZONE5_THRESHOLD_PERCENT: Final = 0.875  # 87.5% - strictly BEFORE warning (see note above)

# Proactive layer zone offsets and weights (Oct 19, 2025)
# Progressive escalation as DM approaches warning threshold
# Zone offsets must be >= 1.0 to have immediate effect on NIBE (integer only)
# Lower offsets accumulate via fractional accumulator but take multiple cycles to apply
#
# ESCALATION HIERARCHY (must be strictly increasing):
# Z1 → Z2 → Z3 → Z4 → Z5 → T1 → T2 → T3 → EMERGENCY
#
# Eight rungs, and every one of them fires. This list said nine and named a WARNING rung
# between Z5 and T1 that no degree-minute value could reach; the ladder is now what the
# code does, checked by test_the_degree_minute_ladder_has_no_gaps.
#
# The handover is exact: Z1..Z5 are percentages of the thermal-mass-adjusted normal_max,
# Z5 bottoming out AT that threshold, and T1 triggers at the same number
# (DM_CRITICAL_T1_MARGIN = 0). Contiguous, no overlap, no gap - for radiators, timber and
# concrete alike, which is the part that was broken when the two layers read the threshold
# in different coordinate systems.
#
# Effective contribution = offset × weight
# Z1: 1.0 × 0.30 = 0.30 (gentle nudge)
# Z2: 1.5 × 0.40 = 0.60 (moderate boost)
# Z3: 2.0 × 0.50 = 1.00 to 2.5 × 0.50 = 1.25 (significant)
# Z4: 2.5 × 0.55 = 1.38 (strong prevention)
# Z5: 3.0 × 0.60 = 1.80 (very strong, at the warning threshold)
# T1: 4.0 × 0.65 = 2.60 (recovery mode, from the warning threshold down)
# T2: 7.0 × 0.81 = 5.67 (strong recovery)
# T3: 8.5 × 0.91 = 7.74 (emergency recovery)
# EMERGENCY: past DM_THRESHOLD_IMMERSION_LIMIT no cuts and no raise - the rest floored at 0 (F-124)
#
PROACTIVE_ZONE1_OFFSET: Final = 1.0  # Light boost (immediate NIBE effect)
# Zone 1 weight uses LAYER_WEIGHT_PROACTIVE_MIN (0.3)
PROACTIVE_ZONE2_OFFSET: Final = 1.5  # Moderate boost
PROACTIVE_ZONE2_WEIGHT: Final = 0.4  # Mid-range weight
PROACTIVE_ZONE3_OFFSET_MIN: Final = 2.0  # Base offset for zone 3
PROACTIVE_ZONE3_OFFSET_RANGE: Final = 0.5  # Additional offset based on severity (0.0-0.5)
PROACTIVE_ZONE3_WEIGHT: Final = 0.50  # Zone 3 weight
PROACTIVE_ZONE4_OFFSET: Final = 2.5  # Strong prevention
PROACTIVE_ZONE4_WEIGHT: Final = 0.55  # Strong weight (below WARNING)
PROACTIVE_ZONE5_OFFSET: Final = 3.0  # Very strong prevention (bridging to WARNING)
PROACTIVE_ZONE5_WEIGHT: Final = 0.60  # Below T1 (0.65)

# Overshoot protection (comfort_layer.py): above its band the comfort layer ramps from the in-band
# correction at the band edge - no later than OVERSHOOT_PROTECTION_START - toward
# OVERSHOOT_PROTECTION_OFFSET_MAX, no deeper than
# OVERSHOOT_PROTECTION_DEEPEST, reaching LAYER_WEIGHT_COMFORT_CRITICAL at OVERSHOOT_PROTECTION_FULL,
# and reads no prices. It replaces -7 C at weight 0.7 from 0.6 C, swapped for a near-neutral vote
# whenever a pricier quarter came into view: two cliffs, about 72 coast entries in 59 days, half of
# them from the price swap (closed loop on the owner's F750 + slab, Jan-Feb 2026). FULL is the
# deepest bank the owner wants a slab to hold before a cold snap; a later full coast measured
# cheaper, but from 1.7-1.8 C on it held the room above target + 1.5 C longer than the cliff did.
OVERSHOOT_PROTECTION_FULL: Final = 1.5  # °C above target for the full coast
# A wider tolerance lets the room drift further below the target, not further above it: the ramp
# starts at the band edge, no later than this. Closed loop on the owner's F750 + slab, plant fitted to
# the pump's own readings of 17 Oct - 5 Nov 2026 (target 21 C, slider 1.2, balanced), against the
# band edge (0.48 C), Nov-Dec 2025 / Jan-Feb 2026 / Mar 2026: the heat pump's electricity cost
# 911.1 -> 887.0 / 1722.5 -> 1714.1 / 220.5 -> 217.6 SEK; hours 1 C or more over the target
# 697.0 -> 575.8 / 717.3 -> 582.2 / 594.3 -> 592.5; immersion heat (Jan-Feb) 38.4 -> 39.5 kWh, the
# pump's dearest quarter 6.13 -> 6.15 kW. From the dead zone (0.2 C) 886.3 / 1701.5 / 212.0 SEK, but
# Jan-Feb 41.9 kWh and 6.65 kW: the coldest morning (12 Jan) found less heat in the slab.
OVERSHOOT_PROTECTION_START: Final = 0.3  # °C above target, at the latest
OVERSHOOT_PROTECTION_OFFSET_MAX: Final = MIN_OFFSET  # what the ramp aims at at FULL: its slope
# The ramp keeps that slope and stops here. Closed loop on the owner's F750 + slab, plant fitted to
# the pump's own readings of 17 Oct - 5 Nov 2026 (target 21 C, slider 1.2, balanced), against the
# ramp to -10, Nov-Dec 2025 / Jan-Feb 2026 / Mar 2026: the heat pump's electricity cost
# 941.8 -> 911.1 / 1760.5 -> 1722.5 / 226.4 -> 220.5 SEK; hours with the compressor stopped outside
# hot water 363.2 -> 310.8 / 168.8 -> 133.1 / 404.9 -> 393.2, and at 60 Hz or more
# 370.8 -> 326.1 / 515.2 -> 460.2 / 42.2 -> 33.8; offset writes 636 -> 505 / 644 -> 511 / 284 -> 188;
# the room's mean 22.01 -> 22.05 / 21.98 -> 22.06 / 22.63 -> 22.72 C; immersion heat (Jan-Feb)
# 37.8 -> 38.4 kWh. Together the three periods cost 2841 / 2861 / 2887 / 2882 SEK stopped at
# -3 / -4 / -6 / -7, 2854 at -5 and 2929 at -10; -3 and -4 held the room 1.5 C over target for 314
# and 191 hours of Jan-Feb, -5 for 132, -10 for 81.
OVERSHOOT_PROTECTION_DEEPEST: Final = -5.0

# A WARM ROOM WAITS FOR CHEAPER HOURS (DecisionEngine._wait_for_cheaper_hours). In an EXPENSIVE or
# PEAK quarter, with the room WAIT_CHEAPER_ROOM_OVER or more over its target and cheaper quarters
# close ahead, on a day the forecast warms WAIT_CHEAPER_WARMING or more within
# WAIT_CHEAPER_WARMING_HOURS, the heat is held at OVERSHOOT_PROTECTION_DEEPEST until the expensive
# run, the warm room or the cheaper hours end. The night's heat still leaving the slab and the
# warming day carry the room: over the closed loop's 132 holds (158 h, 94 of them starting 05-10
# local) its median change was 0.00 C, the largest fall 0.51 C (an evening hold from 22.35 C), and
# no hold ended below the target. The owner's outdoor (BT1) rose 1 C or more from 07:00 to its high
# before 13:00 on 13 of 15 logged days (18 Oct - 7 Nov 2026), 2 C or more on 12; the forecast as
# issued (Open-Meteo) at 07:00 saw the 1 C rise on all 13, the 2 C rise on 8. The hold is deep
# because a racing pump slows only once its degree minutes rise: on the owner's F750 (17 Oct - 7 Nov
# 2026, cuts of two steps or more at DM -250 or deeper and 35 Hz or more, no hot water) a cut to -2
# or below raised DM a median 5.2 a minute over the next hour (5 cuts, DM -317 to -407), one that
# left the register at -1 or above 0.7 (5 cuts, DM -335 to -1074); on 5 Nov 2026 at -2, DM -557 to
# -512, it ran 82-90 Hz.
# Closed loop on the owner's F750 + slab, plant fitted to the pump's own readings of 17 Oct - 5 Nov
# 2026 (target 21 C, tolerance 1.5, balanced, the room read in 0.1 C steps, forecasts as issued),
# against no wait: Nov-Dec 2025 / Jan-Feb 2026 / Mar 2026 / the 18-22 Feb 2026 cold snap
# 891.1 -> 868.9 / 1710.8 -> 1664.2 / 217.0 -> 190.8 / 95.6 -> 90.0 SEK of heat pump electricity,
# immersion heat 43.4 -> 42.9 kWh; this autumn's real days (18 Oct - 4 Nov 2026) 209.6 -> 203.5 SEK.
# Jan-Feb started a day earlier / later / 12 h later: -43.0 / -53.4 / -44.2 SEK, immersion heat
# 36.6 -> 33.3 / 37.0 -> 31.2 / 35.3 -> 33.4 kWh. The four periods together (this autumn's days):
# warming 0.5 / 1.5 / 2 C -58.4 / -104.9 / -99.8 SEK (-2.1 / -1.7 / -4.3); within 4 / 8 h -100.8 /
# -87.5; from 0.3 / 0.5 C over -99.8 / -88.1; held at -2 / -3 / -4 / -7 / -10 -2.2 / -42.8 / -80.9 /
# -100.7 / -71.4 (-7 left the room under its floor 3.8 h instead of 1.6, -10 bought 55.9 kWh of
# immersion heat); also on a day that does not warm once DM is at or past -400 -106.5, immersion
# 47.3 kWh; with no forecast condition +108.5 (the held heat came back at full speed).
WAIT_CHEAPER_ROOM_OVER: Final = 0.1  # °C over the target
WAIT_CHEAPER_WARMING: Final = 1.0  # °C the forecast rises
WAIT_CHEAPER_WARMING_HOURS: Final = 6  # within this many hours
WAIT_CHEAPER_PRICE_RATIO: Final = 0.9  # a cheaper quarter costs at most this share of now
WAIT_CHEAPER_LOOKAHEAD_QUARTERS: Final = 16  # 4 h

# One BT50 sensor step above the mode floor before withholding heat for a forecast warm day.
# Policy assumption; uses the existing weather horizon and register minimum, with the same
# downstream trend, wear, immersion and write guards as every other automatic cut.
WARM_WEATHER_COAST_FLOOR_MARGIN: Final = 0.1
# The coast also needs the room this far above the safety floor. With a low target the mode's floor
# is that limit, and a room cut to -10 just above it kept falling after the coast ended.
# MEASURED 2026-12-05, repository simulator, timber house with radiators, Savings at 18.5 C, seven
# days from 2026-04-01, outdoor 0 to 16 C: lowest room 17.90 C without this margin (18.46 C with
# no coast at all), 17.95 C at 0.3, 18.09 C at 0.5, 18.21 C at 0.7 with the lowest cost of the
# set, 18.45 C at 1.0. The owner chose 0.7 (2026-12-06). It holds at a lower safety floor: the same
# week with the floor at 17, 16 and 15 C and the target 0.5 C above it kept the room 0.26, 0.40 and
# 0.37 C above the floor (2026-12-25).
WARM_WEATHER_COAST_SAFETY_MARGIN: Final = 0.7
# The coast also ends this far under the target. Savings keeps a room a whole degree under its
# target, and a room cut to -10 that far down kept falling after the coast ended when the forecast
# warmth did not come. MEASURED 2026-12-06, repository simulator, timber house with radiators,
# Savings at 22 C, two days at 2 to 12 C with a forecast 8 C too warm: lowest room 20.75 C against
# the 21.0 C floor without this limit (345 minutes at breach depth; 21.69 C with no coast at all),
# 20.91 C at 0.7, 21.08 C at 0.5 with no minute under the floor, 21.22 C at 0.3. May 2024 in the
# same house at Savings: 43.19 SEK without the limit, 43.43 SEK at 0.5, 47.61 SEK with no coast.
# Balanced and Comfort keep their rooms closer to the target than this and are not affected.
WARM_WEATHER_COAST_BELOW_TARGET: Final = 0.5

# Rapid cooling detection (Oct 19, 2025)
# Detects rapid indoor temperature changes and boosts heating proactively
RAPID_COOLING_THRESHOLD: Final = -0.3  # °C/hour for rapid cooling detection
RAPID_COOLING_BOOST_MULTIPLIER: Final = 2.0  # Boost proportional to rate (rate * multiplier)
RAPID_COOLING_BOOST_MAX: Final = 3.0  # Maximum boost for rapid cooling (°C offset)
RAPID_COOLING_WEIGHT: Final = 0.8  # High priority weight (not safety-level)
RAPID_COOLING_OUTDOOR_THRESHOLD: Final = 0.0  # Cold weather threshold for boost (°C)

# Consolidated thermal change thresholds (Oct 19, 2025 - Deduplication). ASSUMED values.
# These constants consolidate multiple similar thresholds with the same semantic meaning
THERMAL_CHANGE_MODERATE: Final = 0.3  # °C or °C/h - moderate temperature change threshold
THERMAL_CHANGE_MODERATE_COOLING: Final = -0.2  # °C/h - moderate cooling rate threshold
# The compressor wear guard's cooling share. The slowest cooling the predictor's two-hour slope can
# show is one BT50 tick (0.1 °C) over the window, and a steady room's slope flips between -0.05, 0
# and +0.05 °C/h on that tick alone: no share there. Two ticks - a room 0.2 °C down in two hours,
# the case #45 gave the whole raise - get the whole raise. Between, a share in proportion. Ramped
# to THERMAL_CHANGE_MODERATE_COOLING instead, the closed loop spent 275 more minutes below the band
# (balanced and comfort) for 8 % less immersion heat; to two ticks, 65 minutes for 4 %.
WEAR_GUARD_STEADY_ROOM_RATE: Final = -0.05  # °C/h - one tick over two hours
WEAR_GUARD_COOLING_RATE: Final = 2 * WEAR_GUARD_STEADY_ROOM_RATE  # °C/h - two ticks

# Consolidated multipliers (Oct 19, 2025 - Deduplication)
# Standard multipliers used across multiple contexts for consistency
MULTIPLIER_REDUCTION_20_PERCENT: Final = 0.8  # 20% reduction (80% of original)
MULTIPLIER_BOOST_30_PERCENT: Final = 1.3  # 30% increase (130% of original)

# Trend-aware damping (Oct 19, 2025)
# Prevents overshoot/undershoot by damping offset based on indoor temperature trend
TREND_DAMPING_WARMING: Final = 0.75  # 25% reduction when warming rapidly
TREND_DAMPING_COOLING_BOOST: Final = 1.15  # 15% boost when cooling rapidly
TREND_BOOST_OFFSET_LIMIT: Final = 3.0  # Don't boost if offset already high (safety)
TREND_DAMPING_NEUTRAL: Final = 1.0  # No damping when trend stable

# Weather prediction layer - Simplified proactive pre-heating (Oct 20, 2025)
# Philosophy: "The heating we add NOW shows up in 6 hours - pre-heat BEFORE cold arrives"
#
# Problem: Concrete slab 6-hour thermal lag causes reactive heating to arrive too late,
#          resulting in thermal debt spirals (DM -1000) followed by 26°C overshoot.
#
# Solution: Simple forecast-based pre-heating scaled by thermal mass:
#   - Forecast ≥4°C drop in next 12h → +0.6°C gentle pre-heat
#   - Indoor cooling ≥0.5°C/h → confirms forecast, maintains +0.6°C
#   - Weight scaled by thermal mass: Concrete 1.28x, Timber 0.85x, Radiator 0.43x
#   - Let SAFETY, COMFORT, EFFECT layers moderate naturally via weighted aggregation
#
# Real-world validation: Prevents 20:00→04:00 emergency cycles and 16:00 overshoot
# The unit shown on the price sensor when the spot-price integration has not (yet) reported one.
# The sensor prefers the user's own integration's unit; this is only the gap-filler during startup
# or a brief outage. It is öre because that is what GE-Spot reports for SE4 (audit F-070).
# Home Assistant repair-issue id raised when there is no electricity price source at all.
# Without prices the price layer abstains entirely - which is correct - but the user has
# `enable_price_optimization` switched on and believes it is trading. A log line does not tell
# them; a repair issue does. (Audit F-123.)
PRICE_SOURCE_ISSUE_ID: Final = "no_price_source"

# EffektGuard drives hot water by toggling NIBE's temporary lux. MyUplink offers it as a switch
# (parameter 50004, F-series), as can a generic Modbus switch on register 48132; nibe_heatpump
# exposes 48132 as a select with five states (F-series, SMO, VVM), which needs an input_boolean
# helper bridge, and gives an S-series the number below. With no entity configured the DHW half
# of EffektGuard does nothing whatsoever. It said so in a
# _LOGGER.debug, while the UI carried on showing a hot-water status, a recommendation and a
# scheduled start time that could never fire. Same rule as the price source: a debug line is not
# telling anyone.
DHW_CONTROL_ISSUE_ID: Final = "no_dhw_control_entity"
PUMP_ISSUE_ID: Final = "pump_not_read"

# An S-series' hot-water boost is "More hot water" (menu 2.1), a number on nibe_heatpump: register
# 40698, holding 697 in a VVM S320's own register export. NIBE's Modbus document for the S-series
# (M12676) does not list it. Written by hand on one VVM S325, 1 started the menu's one-time
# increase and 0 stopped it at once, and switching it on or off in the pump's menu read 1 or 0 in
# Home Assistant (the owner's forum thread, 2026-11-28 to 12-02). What it reads when the pump ends
# the increase by itself has not been read. Any other value is read as neither on nor off.
NIBE_MORE_HOT_WATER_ON: Final = 1
NIBE_MORE_HOT_WATER_OFF: Final = 0

PRICE_UNIT_FALLBACK: Final = "öre/kWh"

WEATHER_FORECAST_DROP_THRESHOLD: Final = -4.0  # °C drop in the daily mean
# A cold snap is a colder DAY, not a colder night: the trigger compares 24-hour means of the forecast,
# so the ordinary day-night swing (a May night reads 8 C below the afternoon) cannot fire it.
# The past day is MEASURED only while the thermal predictor's readings cover it with no forecast
# period (WEATHER_FORECAST_PERIOD_HOURS) unread. The history is restored from storage at start-up:
# three days stale at 15 C, it would make a flat 5 C forecast a cold snap. An unread hour moves a
# 24-hour mean by a twenty-third of that hour's distance from it - under 0.2 C for May's swing,
# against the 4 C trigger - while a restart or a dropped cycle leaves minutes unread.
WEATHER_DAILY_MEAN_HOURS: Final = 24
# Met.no and OpenWeatherMap both give Home Assistant 48 forecast hours, so a whole day fits only
# up to 24 h ahead and a slab's 48-hour horizon stopped there. A day the forecast covers only
# partly is judged once it covers half of it: the day before, moved by how much colder the
# covered hours are than the same clock hours a day earlier (the day-night swing cancels). Half a
# day of evidence is the most a longer lead can stand on; 48 forecast hours then reach 36 h ahead.
WEATHER_PARTIAL_DAY_MIN_HOURS: Final = WEATHER_DAILY_MEAN_HOURS // 2
WEATHER_FORECAST_HORIZON: Final = 12.0  # Hours to scan forecast (matches thermal lag)

# `WeatherData.forecast_hours` MUST be filtered to the future, because every consumer slices it
# POSITIONALLY (`[:3]`, `[:24]`, `[:horizon]`). A stalled weather integration holds a forecast that
# starts hours ago, so an unfiltered `[:3]` reads weather from the past and a cold snap an hour away
# falls outside every horizon - exactly the case pre-heat exists for. Entries whose hour has ENDED
# are dropped; the current hour is kept (current_temp carries the present reading anyway), and an
# all-past forecast becomes EMPTY, which the layers already treat as "no forecast".
WEATHER_FORECAST_PERIOD_HOURS: Final = 1.0  # each forecast entry covers one hour
WEATHER_GENTLE_OFFSET: Final = 2.0  # °C - 0.83 averaged below the one whole step the register needs
WEATHER_INDOOR_COOLING_CONFIRMATION: Final = -0.5  # °C/h - confirms forecast accuracy
LAYER_WEIGHT_WEATHER_PREDICTION: Final = 0.85  # Base weight (scaled by thermal mass)
WEATHER_WEIGHT_CAP: Final = 0.99  # Cap for weather weight (below Safety 1.0)

# Price layer constants (Oct 19, 2025)
# Tolerance scaling: maps UI range (0.5-3.0) to factor range (0.2-1.0)
# Formula: factor = 0.2 + (tolerance - 0.5) * 0.32
# At tolerance 0.5: factor = 0.2 (20% of offset - most conservative)
# At tolerance 3.0: factor = 1.0 (100% of offset - full effect)
PRICE_TOLERANCE_MIN: Final = 0.5  # UI slider minimum
PRICE_TOLERANCE_MAX: Final = 3.0  # UI slider maximum
PRICE_TOLERANCE_FACTOR_MIN: Final = 0.2  # Minimum scaling factor (20%)
PRICE_TOLERANCE_FACTOR_MAX: Final = 1.0  # Maximum scaling factor (100%)

# Heat pump compressor dynamics (Nov 28, 2025)
# Based on typical NIBE F-series compressor behavior
COMPRESSOR_RAMP_UP_MINUTES: Final = 30  # Minutes to reach full speed from idle
COMPRESSOR_COOL_DOWN_MINUTES: Final = 15  # Minutes for thermal stabilization after reduction

# Minimum duration for volatility detection (Jan 4, 2026)
# Used by both price volatility (short price runs) and offset volatility (rapid reversals)
# Based on compressor dynamics: 30 min ramp-up + 15 min cool-down = 45 min
# Single source of truth - use MINUTES for offset tracking, QUARTERS for price logic
MINUTES_PER_QUARTER: Final = 15  # 15-minute price quarters
MINUTES_PER_HOUR: Final = 60
VOLATILE_MIN_DURATION_MINUTES: Final = (
    COMPRESSOR_RAMP_UP_MINUTES + COMPRESSOR_COOL_DOWN_MINUTES
)  # 45min total
VOLATILE_MIN_DURATION_QUARTERS: Final = (
    VOLATILE_MIN_DURATION_MINUTES // MINUTES_PER_QUARTER
)  # 3 quarters (45min / 15min)

# Volatile timing tolerance (Feb 2, 2026)
# Prevents floating-point rounding in time.time() from blocking at the displayed boundary.
# Jan 31 2026 incident: log showed "45min < 45min" still blocking because actual seconds
# were 2699.x which rounds to 45min display but is still < 2700 seconds.
VOLATILE_TIMING_TOLERANCE_SECONDS: Final = 2

# Price forecast lookahead (Nov 27, 2025)
# Forward-looking price optimization: reduce heating when cheaper period coming soon
# Updated Nov 28, 2025: Horizon scales with thermal_mass (configurable 0.5-2.0)
# Updated Dec 2, 2025: Increased from 4h to 5h for better PEAK visibility
PRICE_FORECAST_BASE_HORIZON: Final = 5.0  # hours - base value multiplied by thermal_mass
# Examples of dynamic scaling:
#   thermal_mass 2.0 (heavy concrete slab): 4.0 × 2.0 = 8.0 hours lookahead
#   thermal_mass 1.2 (medium timber):       4.0 × 1.2 = 4.8 hours lookahead
#   thermal_mass 0.8 (light radiator):      4.0 × 0.8 = 3.2 hours lookahead
PRICE_FORECAST_CHEAP_THRESHOLD: Final = (
    0.5  # Price ratio - upcoming < 50% of current = "much cheaper"
)
PRICE_FORECAST_EXPENSIVE_THRESHOLD: Final = (
    1.5  # Price ratio - upcoming > 150% of current = "much more expensive"
)
PRICE_FORECAST_REDUCTION_OFFSET: Final = (
    -1.5
)  # °C - reduce heating when cheap period coming (Dec 5, 2025: strengthened from -1.0)
PRICE_FORECAST_PREHEAT_OFFSET: Final = 2.0  # °C - pre-heat when expensive period coming

# Price layer DM debt gate (Dec 13, 2025)
# When thermal debt exists, price layer should not suppress heating (fighting thermal recovery).
# Instead, contribute a gentle positive offset to aid recovery while respecting user savings intent.
# Uses WEATHER_COMP_DEFER_DM_CRITICAL (-400) as threshold for consistent behavior across layers.
PRICE_FORECAST_DM_DEBT_OFFSET: Final = 0.3  # °C - Gentle recovery offset when in debt

# Heat bought for later stays gentle (PriceAnalyzer.evaluate_layer, raises_fade): a cheap quarter's
# raise and the pre-heat for a dearer period fade over this many degree minutes above
# WEATHER_COMP_DEFER_DM_CRITICAL and are gone at it. A raise makes heat by pulling degree minutes
# down, and the owner's F750 races once they pass -400: median speed 20 Hz from 0 to -300, 38 Hz to
# -400, 76 Hz to -500, 86 Hz beyond (2368 running polls without hot water, 17 Oct - 7 Nov 2026). Its
# own meters gave 6.29 kWh of heat per kWh at about 20 Hz, 5.03 at 30, 3.46 at 59 and 2.98 at 80
# (87 metered hours, 27 Oct - 7 Nov 2026), and with the register at +1 or more it ran a median
# 79 Hz (143 polls, 25 Oct - 5 Nov 2026). Closed loop on the owner's F750 + slab, plant fitted to
# the pump's own readings of 17 Oct - 5 Nov 2026 (target 21 C, tolerance 1.5, balanced, forecasts
# as issued), against the raise left whole: Nov-Dec 2025 / Jan-Feb 2026 / Mar 2026 / the 18-22 Feb
# 2026 cold snap 868.9 -> 845.1 / 1664.2 -> 1636.3 / 190.8 -> 188.8 / 90.0 -> 86.5 SEK of heat pump
# electricity, immersion heat 42.9 -> 38.3 kWh, offset writes 1423 -> 1101, hours with the room
# under its floor (20.8 C) 1.6 -> 2.3; this autumn's real days (18 Oct - 4 Nov 2026) 203.5 -> 195.6
# SEK. Jan-Feb started a day earlier / later / 12 h later: -26.5 / -14.8 / -21.3 SEK, under the
# floor 0.0 -> 1.2 / 2.8 -> 4.8 / 1.7 -> 4.2 h. The four periods together: no raise at all -52.8
# SEK (under the floor 3.8 h); the raise whole where the quarter costs at most 0.3 / 0.4 / 0.6 of
# the next 12 hours' mean and gentle elsewhere -49.9 / -41.4 / -20.8, so a racing charge cost more
# than it saved even in the cheapest quarters; gone at -300 / -350 / -500 instead of -400 -55.6 /
# -49.0 / -45.7; fading over 100 / 300 DM -59.4 / -54.1 (under the floor 2.2 / 4.0 h); without the
# zero-price exception -50.4.
PRICE_RAISE_FADE_DM: Final = 200.0  # DM above WEATHER_COMP_DEFER_DM_CRITICAL

# Volatile price detection - Current run-length approach (Dec 2, 2025)
# A quarter is volatile if its own run is brief (< 3 quarters / 45 min).
# Compressor needs ~45 min to ramp up - brief periods cause wear.
#
# EXAMPLES:
# - EXPENSIVE(4Q), NORMAL(1Q), EXPENSIVE(4Q) → at NORMAL: run=1 → VOLATILE
# - NORMAL(3Q), CHEAP(1Q), NORMAL(3Q) → at CHEAP: run=1 → VOLATILE
# - NORMAL(2Q), CHEAP(4Q), NORMAL(2Q) → at CHEAP: run=4 → NOT VOLATILE
#
# PEAK EXCLUDED: Always gets full response (never suppressed)
# WEIGHT REDUCTION: 0.8 → 0.24 (70% reduction during volatility)
VOLATILE_WEIGHT_REDUCTION: Final = 0.3  # Retain 30% weight during volatility

# Price classification percentile thresholds (Dec 8, 2025)
# Define the boundaries between price classifications
PRICE_PERCENTILE_VERY_CHEAP: Final = 10  # Bottom 10% = VERY_CHEAP
PRICE_PERCENTILE_CHEAP: Final = 25  # 10-25% = CHEAP
PRICE_PERCENTILE_NORMAL: Final = 75  # 25-75% = NORMAL
PRICE_PERCENTILE_EXPENSIVE: Final = 90  # 75-90% = EXPENSIVE
PRICE_PERCENTILE_MEDIAN: Final = 50  # the day's midpoint; guards every band against a plateau

# A day whose prices barely move carries no signal, and percentile RANK cannot see that: it is
# scale-invariant, so it cannot tell a 130 ore spread from a 0.4 ore one. A day that ran from
# 39.80 to 40.20 ore used to earn the full VERY_CHEAP..PEAK banding - a 14 C swing in commanded
# offset - to chase four tenths of an ore.
#
# The test is RELATIVE, not an absolute number of ore, because nothing in the price layer knows
# its unit: PriceData carries none, and GE-Spot publishes whatever the owner configured. An
# absolute threshold would be a hundred times wrong for anyone reporting SEK/kWh.
PRICE_FLAT_DAY_SPREAD_FRACTION: Final = 0.05  # p90-p10 must exceed 5 % of the day's price scale
# Above 90% = PEAK

# Price classification base offsets (Dec 3, 2025, updated Dec 8, 2025)
# Used by price_analyzer.py get_base_offset() for spot price optimization
# These are base values before daytime multiplier (1.5x for EXPENSIVE during 06:00-22:00)
PRICE_OFFSET_VERY_CHEAP: Final = 4.0  # °C - exceptional prices, aggressive pre-heating!
PRICE_OFFSET_CHEAP: Final = 1.5  # °C - good prices, moderate pre-heating (reduced from 3.0)
PRICE_OFFSET_NORMAL: Final = 0.0  # °C - maintain current heating
PRICE_OFFSET_EXPENSIVE: Final = -1.0  # °C - conserve, reduce heating
PRICE_OFFSET_PEAK: Final = MIN_OFFSET  # Maximum reduction (coast through expensive period)
PRICE_DAYTIME_MULTIPLIER: Final = 1.5  # Multiplier for EXPENSIVE during daytime (06:00-22:00)
# The deepest cut the price layer votes, whatever the class, the slider and the mode. A deeper cut
# stops the compressor instead of slowing it, the slab drains, and the heat comes back later from
# the immersion heater or not at all. Closed loop on the owner's F750 + slab (slider 1.2, target
# 21 C), four plant fits, Oct 18 2025 - Apr 30 2026, per season against no limit: heating cost
# comfort 4778 -> 4766 SEK, balanced 4812 -> 4769, savings 5012 -> 4772; immersion heat 304 -> 274,
# 374 -> 276, 637 -> 278 kWh; hours below 20.5 C 30 -> 21, 54 -> 20, 107 -> 17. In PEAK quarters
# (balanced) the compressor stood still 44 % of the time before, 33 % after. Balanced at -1 cost
# 4802 SEK, at -3 4779.
PRICE_OFFSET_DEEPEST_CUT: Final = -2.0

# Pre-PEAK offset (Dec 2, 2025, Updated Dec 3, 2025)
# Start reducing heating BEFORE a PEAK: acting at its start is too late for the pump to slow down.
# Dec 3, 2025: Set to -6.0 for gradual decrease before PEAK (-10.0 was too aggressive)
PRICE_PRE_PEAK_OFFSET: Final = -6.0  # °C - gradual reduction before PEAK arrives
# How far ahead of a PEAK that reduction starts: an hour, so the degree minutes recover and the pump
# can slow down when the PEAK arrives. Closed loop on the owner's F750 + slab, plant fitted to the
# pump's own readings of 17 Oct - 5 Nov 2026 (target 21 C, slider 1.2, balanced), against one quarter,
# Nov-Dec 2025 / Jan-Feb 2026 / Mar 2026: the heat pump's electricity cost 887.0 -> 874.6 /
# 1714.1 -> 1712.7 / 217.6 -> 217.3 SEK; hours at 60 Hz or more in the dearest tenth of the hours
# 18.0 -> 13.7 / 53.6 -> 51.1 (Nov-Dec / Jan-Feb); immersion heat (Jan-Feb) 39.5 -> 41.4 kWh, the
# pump's dearest quarter 6.15 kW both. Eight quarters cost 2787.1 SEK over the three periods against
# 2804.6, but raised that quarter to 6.65 kW on the coldest morning (12 Jan).
PRICE_PRE_PEAK_QUARTERS: Final = 4

# Comfort layer constants (Oct 19, 2025)
COMFORT_DEAD_ZONE: Final = 0.2  # ±0.2°C dead zone (no action)
COMFORT_CORRECTION_MULT: Final = 0.3  # Gentle correction multiplier
COMFORT_TOO_COLD_CORRECTION_MULT: Final = 0.5  # Multiplier for "too cold" correction

# Effect layer peak protection margins and offsets (Dec 8, 2025)
# Power margin thresholds for peak protection decisions (kW)
EFFECT_PEAK_MARGIN_CRITICAL: Final = 0.5  # kW - within 0.5 kW = critical
EFFECT_PEAK_MARGIN_WARNING: Final = 1.0  # kW - within 1.0 kW = warning
# Recommended offsets for peak protection
EFFECT_PEAK_OFFSET_EXCEEDING: Final = -3.0  # Aggressive reduction when exceeding peak
EFFECT_PEAK_OFFSET_CRITICAL: Final = -2.0  # Strong reduction within 0.5 kW
EFFECT_PEAK_OFFSET_WARNING: Final = -1.0  # Moderate reduction within 1.0 kW

# Prediction layer thresholds (Dec 8, 2025)
# Climate-aware pre-heating comfort thresholds (°C deficit before pre-heating)
PREDICTION_COMFORT_THRESHOLD_EXTREME_COLD: Final = 1.0  # Allow 1.0°C deficit at <-15°C
PREDICTION_COMFORT_THRESHOLD_COLD: Final = 0.7  # Allow 0.7°C deficit at -15°C to -5°C
PREDICTION_COMFORT_THRESHOLD_MILD: Final = 0.5  # Allow 0.5°C deficit at >-5°C
# Outdoor temperature boundaries for comfort threshold selection
PREDICTION_OUTDOOR_EXTREME_COLD: Final = -15.0  # °C threshold for extreme cold
PREDICTION_OUTDOOR_COLD: Final = -5.0  # °C threshold for cold
# The most a learned pre-heat may raise, by climate
PREDICTION_PREHEAT_MAX_EXTREME_COLD: Final = 2.0  # Max offset in extreme cold
PREDICTION_PREHEAT_MAX_COLD: Final = 2.5  # Max offset in cold
PREDICTION_PREHEAT_MAX_MILD: Final = 3.0  # Max offset in mild

# DHW optimizer space heating emergency thresholds (Dec 8, 2025)
DHW_SPACE_HEATING_DEFICIT_THRESHOLD: Final = 0.5  # °C indoor deficit to block DHW
DHW_SPACE_HEATING_OUTDOOR_THRESHOLD: Final = 0.0  # °C outdoor temp for emergency check
# DHW trend-based blocking thresholds
DHW_TREND_DEFICIT_THRESHOLD: Final = 0.3  # °C indoor deficit for trend check
DHW_TREND_RATE_THRESHOLD: Final = -0.3  # °C/h cooling rate for trend check

# UFH prediction horizons based on thermal lag research
# Prediction horizons for different UFH types
# 48 h: on the owner's F750 slab, pre-heating a cold snap 6-24 h ahead saved almost no immersion
# heat, 48 h saved most and 72 h little more (docs/research/03). 48 h is also as far as an hourly
# weather forecast reaches.
UFH_CONCRETE_PREDICTION_HORIZON: Final = 48.0
UFH_TIMBER_PREDICTION_HORIZON: Final = 12.0  # hours - 2-3 hour lag (increased from 6h)
UFH_RADIATOR_PREDICTION_HORIZON: Final = 6.0  # hours - <1 hour lag (increased from 2h)

DEFAULT_CURVE_SENSITIVITY: Final = 1.5  # NIBE curve sensitivity (~1.5°C flow change per 1°C offset)

# Weather compensation - EN 442 emitter law (see utils/emitter.py)
#
#   EN 442-1:2014 3.31   emitter output: Phi / Phi_N = (dT / dT_N) ** n
#   EN 442-1:2014 3.23   rated point 75/65/20 => dT_N = 50 K, ARITHMETIC mean.
#                        Never pair this reference with a log-mean dT.
#   EN 1264              underfloor: q = 8.92 * dT ** 1.1 => n ~ 1.1
RADIATOR_POWER_COEFFICIENT: Final = 1.3  # EN 442 exponent n, panel/sectional radiators
RADIATOR_RATED_DT: Final = 50.0  # EN 442 rated excess temperature (75/65/20)
UFH_POWER_COEFFICIENT: Final = 1.1  # EN 1264 exponent n, underfloor (NOT 1.3)

# Design point: the outdoor temperature the emitters were sized for, and the supply they need at
# it. Defaults describe a standard Swedish low-temperature radiator system, erring WARM: a
# too-warm design point over-supplies slightly, a too-cold one silently under-heats, and degree
# minutes cannot detect under-heating that a negative offset causes (they improve as it worsens).
# INTERNAL GAINS. Bodies, appliances and the sun heat a house for free. Demand is NOT linear in
# (indoor - outdoor); it is linear in (balance_point - outdoor), and it reaches zero well before
# the outdoor air reaches room temperature. Ignoring that asks the pump to run hot in mild weather
# - where most of the season's kWh are delivered, and where OEM's measured fleet puts the COP
# penalty at 2.5-3 % per degree of excess flow.
#
# GAINS ARE WATTS, NOT DEGREES. The balance point is DERIVED, never fitted:
#
#     balance_point = indoor_setpoint - INTERNAL_GAINS_W / heat_loss_coefficient
#
# A fixed offset in degrees would make the gains scale with the house's heat loss - a leaky house
# would be credited with MORE free heat than a well-insulated one, from the same bodies and the
# same fridge. Backwards. Watts divided by W/K is the only form that gets this right, and it is
# the form both measured sources below are expressed in.
#
# Measured sources:
#   * heatpumpmonitor.org, 383 monitored systems with a fitted heat-demand line: median implied
#     gains 583 W (750 W among the systems where it fitted non-zero).
#   * OpenEnergyMonitor's SCOP tool: baseTemp 15.5 C against a 19.3 C room. Its source carries the
#     naive no-gains formula COMMENTED OUT, with the note "This approach would need to take into
#     account gains, hence use of degree days approach".
#
# NOT a source: fitting this against NIBE's published heating curve. That fit is DEGENERATE - a
# constant spread lifts the curve by (spread/2)(1 - phi^(1/n)) and the balance point drops it by
# the same basis function, so the two are not separately identifiable and any assumed spread
# manufactures a matching "gains" figure. Fitting the post-fix law to Kuhne's Vaillant curve -
# which contains PROVABLY ZERO gains - still yields 0.3 K at spread 0, 2.6 K at spread 5 and 4.9 K
# at spread 10. A curve fit cannot see gains. Only a wattage can.
INTERNAL_GAINS_W: Final = 600.0  # W of free heat; fleet median 583 W

# A mis-configured heat loss must not drive the balance point somewhere absurd (a 20 W/K entry
# would put it 30 K below the setpoint and switch heating off entirely).
BALANCE_POINT_MIN_OFFSET: Final = 1.0  # C below setpoint, floor
BALANCE_POINT_MAX_OFFSET: Final = 6.0  # C below setpoint, ceiling

DEFAULT_DESIGN_OUTDOOR_TEMP: Final = -15.0  # °C, dimensioning outdoor temperature (DUT/DVUT)
DEFAULT_DESIGN_FLOW_TEMP_RADIATOR: Final = 50.0  # °C supply at DUT for radiators
DEFAULT_DESIGN_FLOW_TEMP_UFH: Final = 35.0  # °C supply at DUT for UFH (NIBE: normally 35-45)
DEFAULT_DESIGN_SPREAD: Final = 5.0  # °C flow-return spread at design load

# Weather compensation TRIMS the pump's own curve, it does not replace it: a correctly tuned curve
# needs a near-zero correction. This bound stops a mis-configured design point from ever
# commanding a large swing in either direction.
WEATHER_COMP_MAX_OFFSET: Final = 3.0  # °C, absolute cap on the compensation offset

# Heat loss coefficient defaults (W/°C)
DEFAULT_HEAT_LOSS_COEFFICIENT: Final = 180.0  # W/°C typical value

# Power estimation defaults (kW)
# Used when actual power sensor unavailable - fallback values
DEFAULT_BASE_POWER: Final = 3.0  # kW typical NIBE heat pump average
TEMP_FACTOR_MIN: Final = 0.5  # Minimum temperature scaling factor
TEMP_FACTOR_MAX: Final = 3.0  # Maximum temperature scaling factor

# Effect tariff peak tracking thresholds (kW)
# Source: Real-world NIBE heat pump consumption patterns
# Prevents recording standby/startup noise as legitimate peaks
# Start with lower threshold for initial learning phase
# System learns from actual usage patterns even during idle periods
PEAK_RECORDING_MINIMUM: Final = 0.5  # kW - lowered from 1.0 for better learning
# Typical NIBE consumption: standby 0.05-0.1 kW, heating 2.5-6.0 kW

# And a CEILING, for the same reason the floor exists: a reading this far outside what a house can
# physically draw is not a peak, it is a broken sensor.
#
# A Swedish domestic service is 16-25 A three-phase (11-17 kW); 35 A (24 kW) is a large villa with
# an EV charger. 100 kW cannot happen behind a domestic main fuse, so nothing real is ever refused
# here - but a mis-scaled reading is, and one of those got all the way into the tariff record:
# `power_kw_from_state` case-folded its unit and read 5000 mW (five watts) as 5 000 000 kW. The
# unit table is fixed, but a number that is persisted for a month and silently governs whether the
# house is throttled deserves a plausibility bound of its own. An astronomical recorded peak does
# not throttle the house - it makes every real quarter look safe against it, and peak protection
# goes quiet for the rest of the month.
PEAK_RECORDING_MAXIMUM: Final = 100.0  # kW - beyond any domestic main fuse; a sensor fault

# Update intervals
UPDATE_INTERVAL_MINUTES: Final = (
    5  # Coordinator update frequency + thermal predictor save throttle interval
)
# A control cycle that cannot read the heat pump runs once more this much later before the failure
# is shown. Home Assistant's myuplink integration polls every 60 s with a 10 s timeout
# (homeassistant/components/myuplink/coordinator.py, 2026.10), so its next poll has ended by then.
# Owner's production 2026-10-14 to 10-24: 11 cycles could not read the pump, and in 6 of them the
# readings were back 70 s later.
HEAT_PUMP_READ_RETRY_SECONDS: Final = 70
# The SPOT PRICE interval. Nordpool settles in quarter-hours, and this is that. It is a DIFFERENT
# concern from the effect tariff's measurement window (BILLING_PERIOD_MINUTES) even though the
# owner's tariff measures over the same 15-minute quarter: one is what electricity costs, the other
# is what the grid peak is billed on. They are kept as separate constants so a change to one model
# cannot silently move the other.
QUARTERS_PER_DAY: Final = 96  # Quarters in a normal (non-DST-transition) day
# Native interval counts a day can have: 92 (spring DST), 96 (normal),
# 100 (autumn DST). Anything else means the source delivered a data gap.
NATIVE_DAY_QUARTER_COUNTS: Final = (92, 96, 100)
# How many consecutive update cycles the coordinator will wait for the heat pump to appear before
# it reports failure. MyUplink can take 45-50 seconds to publish its entities, so waiting is right;
# waiting FOREVER is a silent failure. Unbounded, a user who picked the wrong entity - or who has
# no NIBE at all - keeps a config entry that stays loaded and green indefinitely while the
# integration reads nothing and controls nothing.
#
# At UPDATE_INTERVAL_MINUTES this is a generous margin over any plausible MyUplink start-up.
# How old a reading of the pump may be before it stops being a reading and becomes a memory.
#
# The adapter rejects `unavailable` and `unknown`, so an upstream integration that DIES is caught -
# MyUplink and nibe_heatpump use a coordinator, and their entities go unavailable when polling
# fails. But `manifest.json` also lists mqtt and modbus, and an MQTT sensor holds its last retained
# value indefinitely: if the bridge publishing degree minutes stops, the sensor goes on reporting
# the number it was given hours ago and every other check passes. The pump keeps being driven on it,
# and the real degree minutes could be anywhere - including past the immersion limit.
#
# 30 minutes is deliberately generous: the control loop runs every 5, so any NIBE source reporting
# less often than this cannot support five-minute heat-pump control anyway. (Audit F-015.) It
# guards the readings that drive the pump. The room thermometers and the offset register are read
# without it: they report only when their value changes, so silence there is a steady value.
PUMP_READING_MAX_AGE_MINUTES: Final = 30

STARTUP_MAX_GRACE_ATTEMPTS: Final = 12  # cycles (~1 hour) before a missing pump is an error

STARTUP_GRACE_UPDATES: Final = 1  # Number of full cycles to observe before active control
STARTUP_GRACE_MIN_INTERVAL: Final = 120  # Seconds - minimum lockout before observation cycles

# Thermal predictor history constants (derived from UPDATE_INTERVAL_MINUTES)
SAMPLES_PER_HOUR: Final = 60 // UPDATE_INTERVAL_MINUTES  # 12 samples/hour with 5-min intervals

# ASSUMED control policy: allow one missed cycle; two in a row are not continuous history, and a
# day may miss one.
PREDICTION_MAX_MISSED_CYCLES: Final = 1
# The slack an hourly interval may run over (the learned forecast's observations, the weather
# forecast's hourly points): one missed cycle and the cycle after it, the same allowance the
# predictor's history has.
PREDICTION_MAX_SAMPLE_GAP_MINUTES: Final = UPDATE_INTERVAL_MINUTES * (
    PREDICTION_MAX_MISSED_CYCLES + 1
)
# The coordinator's cycles start this many seconds past each five-minute mark (:00:10, :05:10, ...;
# coordinator._calculate_next_aligned_time). The predictor counts its history in those cycles: a
# reading belongs to the cycle that read the pump, however late in the cycle that was.
UPDATE_ALIGNMENT_SECONDS: Final = 10

# The learned room forecast.
#
# Learning observes hourly, not on the control loop's five minutes: the room sensor (NIBE BT50)
# reports to 0.1 C, and a house warming at a brisk 0.6 C/h moves half a sensor tick in five
# minutes. A building's thermal time constant is hours; the concrete slab in UFH_CONCRETE_* lags
# six of them. 672 hourly observations are 28 days: the earlier half fits the forecast, the later
# half scores it (thermal_forecast.py).
LEARNING_OBSERVATION_INTERVAL_MINUTES: Final = (
    60  # Learning observes hourly, not every control tick
)
LEARNING_OBSERVATION_WINDOW: Final = 672  # 672 hourly observations = 28 days of memory
LEARNING_MIN_OBSERVATIONS: Final = 96  # 96 hourly observations = 4 days before a forecast is fitted
# A forecast may raise the heat once it removes this share of "the room stays as it is"'s squared
# error on the later half of the history. ASSUMED policy.
LEARNING_CONFIDENCE_THRESHOLD: Final = 0.7
# ASSUMED policy, not physics: fit on the earlier half and score on the later half without
# refitting; a full day of scored origins; a room that moved less than the sensor shows carries
# no score.
THERMAL_FORECAST_TRAIN_FRACTION: Final = 0.5
THERMAL_FORECAST_MIN_VALIDATION_ORIGINS: Final = 24
THERMAL_FORECAST_SENSOR_QUANTUM: Final = 0.1  # °C: NIBE BT50 register resolution
THERMAL_FORECAST_RANK_TOLERANCE: Final = 1e-8  # normalized least-squares singular-value cutoff

# Climate zones - Import from dedicated module
# Source: optimization/climate_zones.py
#
# DESIGN PHILOSOPHY:
# - Heating-focused zones (extreme_cold → standard)
# - Latitude-based automatic detection
# - Context-aware DM thresholds per zone
# - Used by decision engine for emergency layer
# - Used by weather compensation for safety margins
#
# Import is done at runtime to avoid circular dependencies - use the climate_zones module directly.

# Storage. Two stores, two schemas, two lifecycles - so two versions.
# Effect store v1 recorded 15-minute quarter peaks (`quarter_of_day`) with no per-sample source.
# The owner's tariff measures the same 15-minute quarter (see effect_layer.py), so a v1 record is
# the SAME billed quantity - migration to v2 CONVERTS it (`quarter_of_day` -> `period_of_day`,
# `source` -> POWER_SOURCE_NONE) rather than discarding it. The only field it cannot recover is
# provenance, so a converted peak is treated as unbillable until fresh measurement replaces it.
EFFECT_STORAGE_VERSION: Final = 2
LEARNING_STORAGE_VERSION: Final = 1
STORAGE_KEY: Final = f"{DOMAIN}_state"
STORAGE_KEY_LEARNING: Final = f"{DOMAIN}_learned_data"

# Services
SERVICE_FORCE_OFFSET: Final = "force_offset"
SERVICE_RESET_PEAK_TRACKING: Final = "reset_peak_tracking"
SERVICE_RESET_PRICE_COMPARISON: Final = "reset_price_comparison"
SERVICE_BOOST_HEATING: Final = "boost_heating"
SERVICE_BOOST_DHW: Final = "boost_dhw"
SERVICE_CALCULATE_OPTIMAL_SCHEDULE: Final = "calculate_optimal_schedule"

# Service parameters
ATTR_OFFSET: Final = "offset"
ATTR_DURATION: Final = "duration"

# Attributes

# DHW (Domestic Hot Water) Optimization Constants
#
# Temperature hierarchy, ASSUMED where a constant below names no source:
# - 20°C (DHW_SAFETY_CRITICAL): below this, price is no longer a reason to wait
# - 30°C (DHW_SAFETY_MIN): Price optimization minimum (allows tank to cool for better price-based heating)
# - 45°C (MIN_DHW_TARGET_TEMP): Minimum user target / NIBE start threshold
# - 50°C (NIBE_DHW_NORMAL_TARGET): Normal comfort target
# - 60°C (DHW_MAX_TEMP): Maximum comfort temperature
#
DHW_MAX_TEMP: Final = 60.0  # °C - Maximum normal DHW temperature (comfort)
DHW_MAX_TEMP_VALIDATION: Final = 65.0  # °C - Absolute maximum for validation (near Legionella temp)
DHW_PREHEAT_TARGET_OFFSET: Final = 5.0  # °C - Extra heating above target for optimal windows
MIN_DHW_TARGET_TEMP: Final = (
    45.0  # °C - Minimum user-configurable DHW target (safety + comfort threshold)
)
DHW_READY_THRESHOLD: Final = (
    52.0  # °C - DHW at normal target (50°C + 2°C buffer for "ready" status)
)

# Legionella / hygiene.
#
# ⚠️ EFFEKTGUARD DOES NOT PROVIDE LEGIONELLA PROTECTION. NIBE DOES.
#
# NIBE's built-in "periodic increase" function (menu 2.9.1 on F-series, 2.4 on S-series -
# NOT 4.9.5, which is schedule blocking) is ACTIVATED FROM THE FACTORY, runs every 14 days
# (7 on S-series), targets a stop temperature of 55 C (settable 55-70, never lower), and
# explicitly uses "the compressor AND the immersion heater". EffektGuard cannot block it,
# and cannot even observe it: Home Assistant's myuplink integration excludes parameters
# 47050 (enable) and 47051 (interval) from the entities it creates.
# Source: NIBE F750 / F730 / F1155 installer manuals, menus 2.9.1 and 5.1.1.
#
# Why EffektGuard's own boost CANNOT perform a Legionella cycle:
# Temporary lux is not a setpoint - it switches the hot-water comfort mode to LUXURY for
# 3/6/12 h, so the tank is driven to the pump's configured LUXURY STOP temperature. Factory
# values, measured on BT6 (the CONTROL sensor): F750 54 C, F730 53 C, F1155 53 C - all BELOW
# the 55 C floor NIBE enforces for its Legionella function. Those setpoints are
# installer-adjustable, so their true value is UNKNOWN to us at runtime. Never hard-code it.
DHW_LEGIONELLA_DETECT: Final = 55.0
"""°C on BT7 taken as evidence that a high-temperature cycle occurred.

A best-effort observation of NIBE's own periodic increase:
  - BT7 is "hot water, DISPLAY"; BT6 is "hot water, CONTROL". Every setpoint acts on BT6.
  - On F1155 / S1155, BT7 is OPTIONAL and may not physically exist.
  - On the owner's F750 the periodic increase reaches 56.2-56.3 C on BT7, and a temporary-lux run
    54.3-55.3 C (54.3-54.9 on BT6) - so a lux run is seen as a cycle only sometimes; the hygiene
    fallback counts its own run without it (dhw_optimizer RULE 2.3).
"""

DHW_LEGIONELLA_PREVENT_TEMP: Final = 56.0
"""°C - target the hygiene fallback (RULE 2.3) reports.

NEVER ACTUALLY WRITTEN TO NIBE: the only DHW actuator is the temporary-lux switch, and the
pump heats to ITS OWN configured lux stop temperature, not to this value.
"""

# Days without any observed high-temperature cycle after which EffektGuard warns the user and runs
# its hygiene fallback (one temporary-lux run, then again after as many days). NIBE's periodic
# increase runs every DHW_LEGIONELLA_MAX_DAYS (14) from the factory - every 14-17 days on the
# owner's F750 - so going well beyond that suggests it has been switched off on the pump.
DHW_LEGIONELLA_OVERDUE_DAYS: Final = 21.0
DHW_LEGIONELLA_MAX_DAYS: Final = 14.0  # Days - Max time without high-temp cycle (hygiene)
DHW_HEATING_TIME_HOURS: Final = 1.5  # Hours to heat DHW tank (typically 1-2h)
DHW_SCHEDULING_WINDOW_MAX: Final = 24  # Max hours ahead for DHW scheduling
DHW_SCHEDULING_WINDOW_MIN: Final = 0.25  # Min hours ahead (15 min minimum for meaningful pre-heat)
# Hours before a set hot-water hour that its scheduled window opens: 8, the owner's choice of
# 2026-11-22 (it was 6, with no reason recorded). On the owner's prices, 13-21 November 2026, the
# cheapest 45-minute run ending by 20:30 (the window keeps DHW_AMOUNT_HEATING_BUFFER before 21:00)
# averaged 190.0 öre/kWh over the 9 evenings searched 8 h back, against 213.8 searched 6 h back.
# Not longer, the owner's reason: the water would cool before it is used.
DHW_SCHEDULED_WINDOW_HOURS: Final = 8

# DHW amount-based scheduling (minutes of hot water available)
# Schedule time = when water should be AVAILABLE (ready), not when heating starts
DHW_MIN_AMOUNT_DEFAULT: Final = 5  # Default: min 5 minutes of hot water at scheduled time
DHW_MIN_AMOUNT_MIN: Final = 1  # Config minimum: 1 minute
DHW_MIN_AMOUNT_MAX: Final = 30  # Config maximum: 30 minutes
CONF_DHW_MIN_AMOUNT: Final = "dhw_min_amount"  # Config key for min hot water minutes

# DHW temperature-based heating rate (measured from real F750 data 2025-12-22)
# 19:00 → 20:00: 23.8°C → 37.8°C = 14°C in 60 min = 14°C/hour
# Used as fallback when insufficient history for dynamic calculation
# The dhw_optimizer uses calculate_heating_rate() for dynamic estimation from BT7 history
DHW_DEFAULT_HEATING_RATE: Final = 14.0  # °C/hour (measured from debug log)

# Plausible band for the DHW tank heating rate (°C/hour). Applied BOTH when a rate is learned
# from BT7 history AND when one is restored from storage: an unchecked restore can load 0.0
# (ZeroDivisionError in estimate_heating_time) or 0.1 (a 200-hour heat-up estimate, which makes
# the scheduler panic-heat immediately at any price, forever).
DHW_HEATING_RATE_MIN: Final = 5.0
DHW_HEATING_RATE_MAX: Final = 25.0

DHW_AMOUNT_HEATING_BUFFER: Final = 0.5  # Hours buffer for scheduling (arrive early, not late)

# DHW optimal window price optimization
# When DHW temp < MIN_DHW_TARGET_TEMP within scheduled window, check if waiting
# for cheaper optimal window is worth it before heating immediately
DHW_OPTIMAL_WINDOW_MIN_SAVINGS: Final = 0.15  # 15% minimum price savings to wait for optimal window
DHW_OPTIMAL_WINDOW_MIN_TIME_BUFFER: Final = (
    0.25  # 15 min buffer before considering "in optimal window"
)

# DHW thermal debt fallback thresholds (used only if climate detector unavailable)
# These are balanced fixed values for rare fallback scenarios
DM_DHW_BLOCK_FALLBACK: Final = -340.0  # Fallback: Never start DHW below this DM
DM_DHW_ABORT_FALLBACK: Final = -500.0  # Fallback: Abort DHW if reached during run

# How far BELOW the block threshold a running DHW cycle is allowed to sink before it gives up.
# Heating hot water takes the compressor away from space heating, so degree minutes ALWAYS fall
# during a cycle. Abort must therefore sit deeper than block, or every cycle that starts near the
# block threshold is aborted on the next tick and the pump cycles (audit F-030). This 160 DM is the
# gap the fallback pair above already encodes: -340 block, -500 abort.
DM_DHW_ABORT_BUFFER: Final = 160.0

# DHW runtime safeguards (monitoring only - NIBE controls actual completion)
DHW_SAFETY_RUNTIME_MINUTES: Final = 30  # Safety minimum heating (emergency)
DHW_NORMAL_RUNTIME_MINUTES: Final = 45  # Normal DHW heating window
DHW_EXTENDED_RUNTIME_MINUTES: Final = 60  # High demand period heating
DHW_URGENT_RUNTIME_MINUTES: Final = 90  # Urgent pre-demand heating

# Power Calculation Constants (Swedish 3-phase standard)
# All NIBE heat pumps in Sweden are 3-phase systems.
#
# This was 240.0 V, and its own comment gave the reason it could not be: "400V between phases,
# 240V phase-to-neutral". Those two numbers contradict each other by a factor of sqrt(3) -
# 400 / sqrt(3) is 230.94, not 240. 240 V is the legacy UK/US figure.
#
# IEC 60038 and EN 50160 declare the European low-voltage supply as 230/400 V, and Sweden is
# 230 V phase-to-neutral. At 240 V every power figure derived from NIBE's BE1/BE2/BE3 phase
# currents came out 4.3 % HIGH - and those figures now feed the monthly peak history that drives
# peak protection, so the bias is not cosmetic.
PUMP_VOLTAGE_PER_PHASE: Final = 230.0  # V - IEC 60038: 230/400 V, phase-to-neutral
PUMP_POWER_FACTOR: Final = 0.95  # Conservative for inverter compressor (real likely 0.96-0.98)

# ============================================================================
# Airflow Optimizer Constants (Exhaust Air Heat Pump)
# ============================================================================
# Description:
#   Original thermodynamic calculations for exhaust air heat pump airflow optimization.
#   Enhanced airflow extracts more heat from exhaust air, improving COP when conditions
#   are favorable. Based on first-principles energy balance.
#
# Physics:
#   Net Benefit = (Extra heat extracted) + (COP improvement) - (Ventilation penalty)
#   Q_extract = ṁ × cp × ΔT = (flow_m³h / 3600) × 1.2 kg/m³ × 1.005 kJ/kg·K × 12°C
#   COP_enhanced ≈ 1.20 × COP_standard (warmer evaporator from enhanced airflow)
#   Q_penalty = ṁ × cp × (T_indoor - T_outdoor)
#
# When Enhanced Airflow Helps:
#   Outdoor °C | Min Compressor % | Expected Gain
#   +10        | 50%              | +1.3 kW
#   0          | 50%              | +0.9 kW
#   -5         | 62%              | +0.7 kW
#   -10        | 75%              | +0.4 kW
#   < -15      | Don't enhance    | Negative
#
# Reference:
#   - Original thermodynamic first-principles analysis
#   - NIBE F750 ventilation specifications
# ============================================================================

# Physical constants for airflow calculations
AIRFLOW_AIR_DENSITY: Final = 1.2  # kg/m³ at ~20°C
AIRFLOW_SPECIFIC_HEAT: Final = 1.005  # kJ/kg·K for air
AIRFLOW_EVAPORATOR_TEMP_DROP: Final = 12.0  # °C typical temperature drop through evaporator

# Default flow rates for NIBE F750 (m³/h)
# Standard: Normal ventilation speed (speed 2)
# Enhanced: Maximum ventilation speed (speed 4)
AIRFLOW_DEFAULT_STANDARD: Final = 150.0  # m³/h - Normal ventilation
AIRFLOW_DEFAULT_ENHANCED: Final = 252.0  # m³/h - Maximum ventilation

# The airflow COP-improvement constants that lived here are gone with the term that used them.
# Extracting more heat from more air and "improving the COP" are the same joules: at constant
# electrical input the first law gives d(Q_cond) = d(Q_evap) = P_el * d(COP). Adding both counted
# the heat twice, and made a net thermal LOSS look like a gain across the whole heating season.
# See optimization/airflow_optimizer.py.

# Temperature thresholds
AIRFLOW_OUTDOOR_TEMP_MIN: Final = -15.0  # °C - Never enhance below this (penalty exceeds gains)
AIRFLOW_INDOOR_DEFICIT_MIN: Final = 0.2  # °C - Minimum deficit to trigger enhancement

# Compressor threshold calculation
# Minimum compressor % needed for enhanced flow to be beneficial
# Colder outside → need higher compressor output to justify extra ventilation
# Formula: threshold = 61 + slope * outdoor_temp (for outdoor_temp < 0)
# Base raised from 50% to 61% (81 Hz) based on real-world observations showing
# enhancement at lower Hz caused cooling during periods when pump was struggling
AIRFLOW_COMPRESSOR_BASE_THRESHOLD: Final = 61.0  # % base threshold at 0°C (81 Hz)
AIRFLOW_COMPRESSOR_SLOPE: Final = -2.5  # Increase by 2.5% per degree below 0°C

# Temperature deficit thresholds for duration calculation (°C)
AIRFLOW_DEFICIT_SMALL_THRESHOLD: Final = 0.3  # Small deficit boundary
AIRFLOW_DEFICIT_MODERATE_THRESHOLD: Final = 0.5  # Moderate deficit boundary
AIRFLOW_DEFICIT_LARGE_THRESHOLD: Final = 1.0  # Large deficit boundary

# Outdoor temperature thresholds for duration caps (°C)
AIRFLOW_TEMP_COLD_THRESHOLD: Final = -10.0  # Very cold - apply duration cap
AIRFLOW_TEMP_COOL_THRESHOLD: Final = -5.0  # Cool - apply moderate duration cap

# Duration calculation for enhanced airflow (minutes)
AIRFLOW_DURATION_SMALL_DEFICIT: Final = 15  # minutes for deficit < 0.3°C
AIRFLOW_DURATION_MODERATE_DEFICIT: Final = 20  # minutes for deficit 0.3-0.5°C
AIRFLOW_DURATION_LARGE_DEFICIT: Final = 45  # minutes for deficit 0.5-1.0°C
AIRFLOW_DURATION_EXTREME_DEFICIT: Final = 60  # minutes for deficit > 1.0°C
AIRFLOW_DURATION_COLD_CAP: Final = 20  # minutes cap when outdoor < -10°C
AIRFLOW_DURATION_COOL_CAP: Final = 30  # minutes cap when outdoor < -5°C

# Indoor temperature trend threshold for enhancement decision
AIRFLOW_TREND_WARMING_THRESHOLD: Final = 0.1  # °C/h - already warming, let stabilize
AIRFLOW_TREND_COOLING_THRESHOLD: Final = -0.10  # °C/h - cooling despite enhanced = stop

# Configuration keys
CONF_ENABLE_AIRFLOW_OPTIMIZATION: Final = "enable_airflow_optimization"
CONF_AIRFLOW_STANDARD_RATE: Final = "airflow_standard_rate"  # m³/h
CONF_AIRFLOW_ENHANCED_RATE: Final = "airflow_enhanced_rate"  # m³/h

# NIBE Enhanced Ventilation (F750/F730)
# Controls the "Increased Ventilation" switch on exhaust air heat pumps
# Entity pattern: switch.{device}_increased_ventilation
# THE VENTILATION FAN COULD CYCLE FOREVER, AND THE GUARD MEANT TO STOP IT GUARDED NOTHING.
#
# NIBE_VENTILATION_MIN_ENHANCED_DURATION was 5 minutes - exactly UPDATE_INTERVAL_MINUTES - so a
# turn-off was permitted on the very next coordinator tick. And nothing at all guarded the turn-ON.
# A decision that oscillates around its threshold, which is what a marginal COP gain does, produced
# twelve fan state changes an hour, indefinitely. On an exhaust-air F750 every one of them perturbs
# the source air the compressor is drawing from.
#
# It was also shorter than the SHORTEST duration the airflow optimizer ever recommends
# (AIRFLOW_DURATION_SMALL_DEFICIT, 15 min) - so it could never enforce even the mildest of them.
# The optimizer's own `duration_minutes` is now the minimum run time; this is only a floor under it,
# for the case where a decision arrives with no duration at all.
NIBE_VENTILATION_MIN_ENHANCED_DURATION: Final = 15  # Minimum minutes to run enhanced

# And a minimum REST before enhancing again, which did not exist. Without it the fan can go
# ON -> hold -> OFF -> ON on the next tick, and the minimum run time above just sets the period of
# the oscillation rather than preventing it.
NIBE_VENTILATION_MIN_REST_DURATION: Final = 15  # Minimum minutes at normal before re-enhancing

# "HARD FLOOR, ALWAYS HEAT BELOW THIS" IS WHAT THIS SAID, AND IT IS NOT TRUE.
#
# Below 20 C the optimizer stops WAITING FOR A CHEAPER PRICE. It does not heat unconditionally, and
# it must not: two things still outrank the hot water, and both are deliberate.
#
#   * CRITICAL THERMAL DEBT. Running a DHW cycle takes the compressor away from space heating, and
#     doing that while the house is already in deep degree-minute debt is how a recoverable debt
#     becomes an immersion-heater one.
#   * THE HOUSE ITSELF BEING BELOW ITS SAFETY FLOOR. The owner's rule, in his own words: "DHW wins,
#     but never below safety."
#
# Verified by driving the real scheduler at 15 C - five degrees under this "hard floor":
#
#     DHW 15 C, DM  -150, indoor 21.0  ->  heats            (DHW_SAFETY_MINIMUM)
#     DHW 15 C, DM -1400, indoor 21.0  ->  does NOT heat    (CRITICAL_THERMAL_DEBT)
#     DHW 15 C, DM  -150, indoor 17.0  ->  does NOT heat    (SPACE_HEATING_EMERGENCY)
#
# The code is right. The comment was the lie, and it is the kind of lie that gets a safety rule
# "restored" by the next reader who trusts it.
DHW_SAFETY_CRITICAL: Final = 20.0  # °C - below this, price stops being a reason to defer
DHW_SAFETY_MIN: Final = 30.0  # °C - Safety minimum (can defer if 20-30°C during expensive periods)
DHW_COOLING_RATE: Final = 0.5  # °C/hour - Conservative DHW tank cooling estimate

# Unit conversion
WATTS_PER_KILOWATT: Final = 1000.0
KILOWATTS_PER_MEGAWATT: Final = 1000.0
MILLIWATTS_PER_KILOWATT: Final = 1_000_000.0

# Where a power reading came from. The monthly effect tariff may only be billed against a real
# measurement, so the value has to carry its own provenance - asking whether a power ENTITY is
# configured tells you nothing about whether it answered this cycle.
POWER_SOURCE_EXTERNAL_METER: Final = "external_meter"
POWER_SOURCE_NIBE_CURRENTS: Final = "nibe_currents"  # any pump's own; the word is stored
POWER_SOURCE_ESTIMATE: Final = "estimate"
POWER_SOURCE_NONE: Final = "none"

# BILLABLE and USABLE-AS-A-CONTROL-THRESHOLD are two different questions, and conflating them broke
# the integration's headline feature for everyone without a whole-house meter.
#
# BILLABLE: the Swedish effect tariff bills whole-house grid IMPORT, so only a whole-house meter can
# produce a number that belongs in a billing figure. NIBE phase currents (BE1/BE2/BE3) measure the
# heat pump and nothing else - not the oven, not the EV charger. Estimates are fabricated. Neither
# may be reported to the owner as "your monthly peak".
BILLABLE_POWER_SOURCES: Final = frozenset({POWER_SOURCE_EXTERNAL_METER})

# PEAK CONTROL: a reading does not have to be the billed quantity to be worth acting on. The heat
# pump is the dominant CONTROLLABLE load in the house, and `should_limit_power` compares this
# quarter against the month's own recorded peaks - so a NIBE-only history compared against NIBE-only
# power is self-consistent, and it still throttles the pump when the pump is the thing spiking.
#
# The whole-house meter is OPTIONAL in the config flow. Gating peak RECORDING on billability alone
# left `_monthly_peaks` permanently empty for those users, and `should_limit_power` returns
# "OK - no peaks recorded yet" on an empty history: peak protection silently never fired at all.
# `main` allowed phase currents here (`has_external_power_sensor or phase1_current is not None`) and
# ran a winter that way.
#
# Estimates stay out of BOTH. A number derived from compressor Hz is not a measurement, and driving
# peak protection from it would throttle the house on the strength of a guess.
PEAK_CONTROL_POWER_SOURCES: Final = frozenset(
    {POWER_SOURCE_EXTERNAL_METER, POWER_SOURCE_NIBE_CURRENTS}
)

# AN IMPLAUSIBLE READING IS NOT A READING.
#
# `get_current_state` already says this about a MISSING sensor: "Never substitute a plausible
# constant for a missing one: that makes a broken installation indistinguishable from a healthy
# one and still writes a curve offset to the pump." A reading that is physically impossible is the
# same thing wearing a number, and the mechanism that produces one is mundane: NIBE's Modbus
# registers hold temperatures in DECI-degrees, so a hand-written YAML that omits `scale: 0.1`
# reports BT50's 213 as 213.0 C rather than 21.3 C. The repo's own Modbus simulator documents
# exactly that register, with exactly that value.
#
# 213 C indoor is not a rounding error. The comfort layer reads a 192 C overshoot and commands
# -10.0 C at critical weight, forever - maximum heat reduction in a Swedish January - and the
# 18 C safety floor never fires, because the safety layer is reading the same 213 C.
#
# These bands are applied AFTER unit conversion to °C. They are deliberately wide: their job is to
# catch a value that cannot be a temperature at all, not to second-guess a working sensor.
#
# Indoor, the deci-degree mistake goes both ways. A missing scale reads a room ten times too warm,
# above the maximum; a scale applied twice reads it a tenth, and a room no warmer than the maximum
# then reads no more than the minimum. Anything between is a room, however cold - and a cold room is
# the one the 18 C safety floor exists for. NIBE's Modbus registers hold tenths of a degree.
NIBE_DECI_DEGREE_FACTOR: Final = 10
INDOOR_SENSOR_PLAUSIBLE_MAX: Final = 30.0
INDOOR_SENSOR_PLAUSIBLE_MIN: Final = INDOOR_SENSOR_PLAUSIBLE_MAX / NIBE_DECI_DEGREE_FACTOR

# Outdoor air (BT1). Kiruna reaches -40 C; the band leaves room below it and well above any
# habitable summer. A mis-scaled BT1 reading -105 C demands a 96.8 C flow temperature and pushes the
# degree-minute warning threshold to -1450 - fifty short of the immersion limit - so the immersion
# heater engages with no warning at all.
PUMP_OUTDOOR_PLAUSIBLE_MIN: Final = -50.0
PUMP_OUTDOOR_PLAUSIBLE_MAX: Final = 50.0

# Heating water (BT25/BT63 supply, BT3 return). It cannot freeze and it cannot boil.
PUMP_WATER_PLAUSIBLE_MIN: Final = 0.0
PUMP_WATER_PLAUSIBLE_MAX: Final = 100.0
NIBE_FRACTIONAL_ACCUMULATOR_THRESHOLD: Final = (
    1.0  # °C - Write to NIBE when accumulator crosses ±1.0
)

# NIBE source-entity discovery patterns (issue #18: multi-source support)
# EffektGuard reads NIBE data from entities created by ANY of these integrations:
#   - myuplink (cloud): sensor.<system>_current_outd_temp_bt1,
#     number.<system>_degree_minutes, number.<system>_heating_offset_climate_system_1
#     (writable parameters are NUMBER entities; ids carry names, not parameter ids)
#   - nibe_heatpump (local NibeGW/Modbus): ids from yozik04/nibe coil names, e.g.
#     sensor.bt1_outdoor_temperature_40004, number.degree_minutes_16_bit_43005,
#     number.heat_offset_s1_47011 (writable coils are NUMBER entities)
#   - generic modbus YAML + template numbers (user-defined names)
# Matching: lowercase substring of entity_id; keys are tried in dict order and each
# entity satisfies at most ONE key, so a specific key MUST come before a broader one
# that would also match its entities.
# Register references (yozik04/nibe, file nibe/data/f1155_f1255.json — the map
# HA's nibe_heatpump integration uses): BT1=40004, BT2=40008, BT3=40012, BT7=40013, BT6=40014,
# BT50=40033, BT25=40071, DM=40940 (32-bit)/43005 (16-bit, Modbus), offset S1=47011,
# compressor state=43427, compressor frequency=43136, prio=43086,
# BE1/BE2/BE3=40083/40081/40079.
# MyUplink gives an F750 the same numbers (its parameter list, 2026-11-04), except the compressor
# frequency, 41778 there (#159), and prio, 49994. 40941 is MyUplink's DM id on some models
# (second word of 40940).
NIBE_DISCOVERY_PATTERNS: Final[dict[str, list[str]]] = {
    "outdoor_temp": ["_bt1", "bt1_", "outdoor_temp", "outd_temp", "40004"],
    # NOTE: no short "room_temp" - "bedroom_temp" etc. contain it as a
    # substring; BT50-suffixed ids (nibe_heatpump/myuplink) match via _bt50
    "indoor_temp": ["_bt50", "bt50_", "room_temperature", "40033"],
    # NOTE: no bare "_bt2"/"bt2_" - it would substring-match BT20/BT21/BT22
    # exhaust-air sensors; BT2 entities are covered by "supply_temp"
    # (nibe_heatpump bt2_supply_temp_s1_40008) and "supply_line" (MyUplink)
    "supply_temp": [
        "_bt25",
        "bt25_",
        "_bt63",
        "bt63_",
        "supply_temp",
        "supply_line",
        "heating_medium_supply",
        "40008",
        "40071",
    ],
    "return_temp": ["_bt3", "bt3_", "return_temp", "return_line", "40012"],
    "dhw_top_temp": ["_bt7", "bt7_", "hw_top", "hot_water_top", "40013"],
    "dhw_charging_temp": [
        "_bt6",
        "bt6_",
        "hw_bottom",
        "hw_charging",
        "hw_load",
        "hot_water_charging",
        "40014",
    ],
    "degree_minutes": ["degree_minutes", "gradminuter", "40940", "43005", "40941"],
    "offset": ["heat_offset", "heating_offset", "offset", "47011"],
    # The pump's current maximum frequency: MyUplink "Max compressor frequency", nibe_heatpump
    # "Compr. current max.freq." (43123, F-series) and "Max frequency compressor" (31043, S-series).
    # Ahead of compressor_hz, whose "compressor_frequency" it contains: one key per entity.
    "compressor_hz_max": [
        "max_compressor_frequency",
        "compr_current_max_freq",
        "max_frequency_compressor",
        "43123",
        "31043",
    ],
    # nibe_heatpump on an SMO 20/40 or VVM 225/310/320/325/500: the outdoor unit's "EB101-EP14
    # Actual Cpr Frequency Outdoor Unit" (44701)
    "compressor_hz": ["compressor_frequency", "actual_cpr_frequency", "43136", "41778"],
    "compressor_status": ["compressor_state", "status_compressor", "compressor_status", "43427"],
    # "prio" also matches "priority" (MyUplink naming) as a substring
    "prio": ["prio", "43086"],
    "phase1_current": ["current_be1", "_be1", "phase_1_current", "40083"],
    "phase2_current": ["current_be2", "_be2", "phase_2_current", "40081"],
    "phase3_current": ["current_be3", "_be3", "phase_3_current", "40079"],
    "dhw_amount": ["hot_water_amount", "hw_amount"],
    # The immersion heater's power: MyUplink "Power internal add. heat", nibe_heatpump "Int. el.add.
    # Power" (43084, F-series) and "Power internal additional heat" (31028, S-series). Not "Max int
    # add. power" (47212) or "Immersion heater power, emergency mode" (43029): settings.
    "immersion_power": ["power_internal_add", "int_el_add_power", "43084", "31028"],
}

# Entity-id substrings that must never be matched by discovery
# 47394 = MyUplink "control room sensor syst" (configuration, not a temperature)
# "Max compressor frequency, heating" (40322, S-series 30142) is not the pump's current maximum.
# The frequency the compressor was asked for (40321, S-series 30141/31857), the one it aims at
# (43182) and its minimum (MyUplink 43122) all hold "compressor_frequency"; only the one it runs at
# is the compressor frequency, and nibe_heatpump creates the request first.
# (EffektGuard's own entities are excluded by registry platform, not by name)
NIBE_DISCOVERY_EXCLUDE: Final[list[str]] = [
    "47394",
    "control_room_sensor",
    "compressor_frequency_heating",
    "compressor_frequency_request",
    "compressor_frequency_target",
    "requested_compressor_frequency",
    "min_compressor_frequency",
]

# Entities of the nibe_heatpump integration (registry platform) that are never discovered, matched
# against the coil's own name (its registry name: no device prefix, and it survives a renamed entity
# id). A NIBE with more circuits, outdoor units or cooling names those with the same words as the
# ones EffektGuard reads, and the first match wins in the order Home Assistant created the states -
# which a restart changes (#158). Names as in nibe 2.25.0's model lists, which nibe_heatpump uses.
NIBE_HEATPUMP_PLATFORM: Final = "nibe_heatpump"
# The integrations that make a device of each NIBE pump
NIBE_DEVICE_PLATFORMS: Final = ("myuplink", NIBE_HEATPUMP_PLATFORM)
# How the titles of the degree minutes begin in NIBE's lists, and no setting's ("Limit DM": 40019, older)
NIBE_DEGREE_MINUTES_TITLES: Final = ("degree minutes", "limit dm")
NIBE_HEATPUMP_EXCLUDE: Final[dict[str, list[str]]] = {
    # Climate systems 2-8: EP21-EP23 and EP44-EP47 ("EP21-BT2 Supply temp S2", "Supply line
    # (EP21-BT2)"), and "Room average temp clim. system 2 (BT50)". Not applied when the offset
    # picked in setup is one of theirs.
    "other_circuit": [
        "ep21",
        "ep22",
        "ep23",
        "ep44",
        "ep45",
        "ep46",
        "ep47",
        "clim_system_2",
        "clim_system_3",
        "clim_system_4",
        "clim_system_5",
        "clim_system_6",
        "clim_system_7",
        "clim_system_8",
    ],
    # Outdoor units 2-8 of an SMO 40 / SMO S40 (EB102-EB108) and the S135 exhaust-air module:
    # EffektGuard reads the first outdoor unit, EB101.
    "other_unit": ["eb102", "eb103", "eb104", "eb105", "eb106", "eb107", "eb108", "s135"],
    # Not a heating reading: cooling ("Cool Degree Minutes", the cooling module EQ1's "EQ1-BT64 Cool
    # Supply Temp" and "Return line (EQ1-BT65)", and BT64, "Supply temperature (BT64)"); BT70, the
    # hot-water comfort supply; and settings that contain "prio" (the OPT boiler's, the smart energy
    # source's - "SES" - "prio hot water opt", "Permit prioritised additional heat", "Speed
    # circ.pump add prio", "All sub units operating prio").
    "not_a_reading": [
        "cool",
        "eq1",
        "bt64",
        "bt70",
        "opt_boiler",
        "energy_source",
        "ses",
        "prio_hot_water_opt",
        "prioritised",
        "circ_pump",
        "sub_units",
    ],
}
# The circuit of an offset entity: nibe_heatpump's "Heat Offset S2" (F-series, SMO, VVM) and
# "Heating offset climate system 2" (S-series), as entity ids.
NIBE_OFFSET_CIRCUIT_PATTERN: Final = r"heat(?:ing)?_offset_(?:s|climate_system_)(\d)(?:_|$)"

# Keys that trigger re-discovery on the update cycle while missing.
# Source integrations (modbus, nibe_heatpump, myuplink) may create their
# entities AFTER EffektGuard's first discovery pass during HA startup.
NIBE_DISCOVERY_CORE_KEYS: Final[tuple[str, ...]] = ("outdoor_temp", "indoor_temp", "supply_temp")

# Looked for in the same way, because nibe_heatpump creates most of its entities turned off and the
# owner may turn these on much later. A look for them alone replaces no entity that is found.
NIBE_DISCOVERY_LATE_KEYS: Final[tuple[str, ...]] = (
    "degree_minutes",
    "dhw_top_temp",
    "immersion_power",
    "compressor_hz",
)

# Re-discover fast for this many attempts, then fall back to a slow retry
# so a source integration appearing hours after HA start is still picked up
# without rescanning every cycle forever when a sensor genuinely does not
# exist (e.g. no BT50 room sensor - a legitimate configuration).
PUMP_DISCOVERY_MAX_ATTEMPTS: Final = 12
PUMP_DISCOVERY_SLOW_RETRY_CYCLES: Final = 6  # every 6th update cycle (~30 min)

# Cache keys that must be temperature sensors (validated by device_class/unit)
PUMP_TEMPERATURE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "outdoor_temp",
        "indoor_temp",
        "supply_temp",
        "return_temp",
        "dhw_top_temp",
        "dhw_charging_temp",
    }
)

# Discovery candidate ranks: lower wins. Manual overrides always win; a live
# entity backed by the entity registry (a real integration) beats a live
# entity without a registry entry (template/MQTT/modbus YAML lookalikes),
# which beats a registry entry without a state yet (stale/still-loading
# entries otherwise win by iteration order and read as defaults forever).
PUMP_DISCOVERY_RANK_MANUAL: Final = -1
PUMP_DISCOVERY_RANK_LIVE: Final = 0
PUMP_DISCOVERY_RANK_LIVE_UNREGISTERED: Final = 1
PUMP_DISCOVERY_RANK_REGISTRY_ONLY: Final = 2

# Switch entity discovery (separate domain scan)
NIBE_SWITCH_DISCOVERY_PATTERNS: Final[dict[str, list[str]]] = {
    "increased_ventilation": ["increased_ventilation"],
}

# Cache keys that hold manual config-flow overrides (override beats discovery)
# Maps discovery cache key -> CONF_* config key
PUMP_MANUAL_OVERRIDE_KEYS: Final[dict[str, str]] = {
    "outdoor_temp": CONF_OUTDOOR_TEMP_ENTITY,
    "indoor_temp": CONF_INDOOR_TEMP_ENTITY,
    "supply_temp": CONF_SUPPLY_TEMP_ENTITY,
    "return_temp": CONF_RETURN_TEMP_ENTITY,
    "dhw_top_temp": CONF_DHW_TEMP_ENTITY,
    "dhw_charging_temp": CONF_DHW_CHARGING_TEMP_ENTITY,
}

# Sensor states that mean "no valid reading": -32768 is the s16 unknown-value
# marker (MyUplink API and disconnected Modbus sensors); -3276.8 is the same
# marker after the common x10 scale factor. Treated as unavailable.
PUMP_UNKNOWN_VALUE_MARKERS: Final[frozenset[float]] = frozenset({-32768.0, -3276.8})

# Re-sync the tracked offset from the entity when it disagrees and no
# write happened within this window (external change or failed write)
PUMP_OFFSET_RESYNC_MINUTES: Final = 15

# States treated as "active" when reading status entities.
# Covers on/off style states plus nibe_heatpump mapped coil states
# ("Running"/"Starting" from compressor state 43427). Compared lowercase.
NIBE_STATUS_ACTIVE_STATES: Final[frozenset[str]] = frozenset(
    {"on", "true", "1", "yes", "running", "starting"}
)

# Priority register 43086 identifies what the compressor is serving:
# 10=Off, 20=Hot Water, 30=Heat, 40=Pool, 41=Pool 2, 50=Transfer, 60=Cooling
# (yozik04/nibe, nibe/data/f1155_f1255.json). nibe_heatpump exposes the mapped
# strings, raw Modbus the numbers, MyUplink its own enum text. A run with
# hot-water priority must NOT count as space heating. Compared lowercase;
# unknown values leave the pattern-based status reads untouched.
NIBE_PRIO_HOT_WATER_STATES: Final[frozenset[str]] = frozenset(
    {"hot water", "hot_water", "20", "20.0"}
)
NIBE_PRIO_HEATING_STATES: Final[frozenset[str]] = frozenset({"heat", "heating", "30", "30.0"})
NIBE_PRIO_OFF_STATES: Final[frozenset[str]] = frozenset({"off", "10", "10.0"})

# Compressor frequency above this means the compressor is running.
# Used to derive is_heating when no parseable status entity exists
# (raw Modbus 43427 is a numeric enum: 20=Stopped 40=Starting 60=Running).
NIBE_COMPRESSOR_ACTIVE_HZ_THRESHOLD: Final = 1.0  # Hz

# THE IVT (adapters/ivt_adapter.py), as the custom integration bosch_buderus_heating publishes it
# (read in version 0.9.5 and on an AirX 409). A unique id is "<gateway number>:<path>", with
# IVT_LOCAL_ONLY before the path while only the pump's local access gives the reading; names and
# entity ids follow Home Assistant's language. {circuit} is the heating circuit of the room setting
# that the owner picked, e.g. "heatingCircuits:hc1".
IVT_PLATFORM: Final = "bosch_buderus_heating"
IVT_LOCAL_ONLY: Final = "local_only:"
IVT_ROOM_SETTING_SUFFIX: Final = ":manualRoomSetpoint:control"  # of the number's unique id
IVT_SENSORS: Final[dict[str, str]] = {
    "outdoor_temp": "gateway:outdoor_temperature",
    "supply_temp": "gateway:supply_temperature",
    "return_temp": "gateway:return_temperature",
    "supply_setpoint": "heatSources:currentSupplySetpoint",
    "controller_output": "signals:SRC.SystemPowerSetp",  # turned off by default
    "dhw_top_temp": "heatSources:dhw:cylinderTemperature",  # turned off by default
    "status": "heatSources:hs1:refrigerant:status",
    "heat_demand": "heatSources:actualHeatDemand:values",
    "compressor_hz": "gateway:modulation",
    "compressor_power": "heatSources:compressor:powerElecActual",
    "immersion_power": "heatSources:eHeater:powerElecActual",
    "indoor_temp": "{circuit}:roomtemperature",  # only with a room unit
}
IVT_CONTROLS: Final[dict[str, str]] = {
    "operating_mode": "{circuit}:operationMode:control",
    "hot_water_boost": "dhwCircuits:dhw1:charge:control",
}
# The setup refuses without these. Nothing is written without one of the first five, nor without the
# heat demand while the pump heats hot water (IVT_CHANGING_OVER); without the mode nobody knows
# whether the room setting counts.
IVT_REQUIRED: Final = (
    "outdoor_temp",
    "supply_temp",
    "supply_setpoint",
    "controller_output",
    "status",
    "heat_demand",
    "operating_mode",
)
IVT_MODE_MANUAL: Final = "manual"  # in "auto" and "off" the pump ignores the room setting
IVT_SPEED_MAX_PCT: Final = 100  # the compressor's speed is a share of its maximum

# Degree minutes, from the output of the pump's own controller, which holds the same debt:
# output % = PER_DEGREE * (target supply - supply) + PER_DEGREE_MINUTE * debt. MEASURED on an AirX
# 409, 24-25 December 2026, one reading a minute: over 569 readings of heating and hot water this
# stayed within 1.1 points of the output (0.27 on average), but for the minute in which the target
# changes. The compressor started at 45 % (-235 to -240) and stopped at 2 % (-34 to -43). At 100 %
# the debt is at least what the output says.
IVT_OUTPUT_PER_DEGREE: Final = 1.02
IVT_OUTPUT_PER_DEGREE_MINUTE: Final = 0.150
# What the status and the heat demand read while the pump changes over from hot water to heating.
# Its output says nothing about the debt then, and does again once the pump heats. MEASURED on the
# same pump after two hot-water charges: four minutes at 38 %, after which it had kept its debt, and
# six at 37 %, after which it had dropped 220 of 480 degree minutes.
IVT_HOT_WATER: Final = "dhw"  # the status, all through a hot-water charge
IVT_CHANGING_OVER: Final = (IVT_HOT_WATER, "ch")
# The integration reads each value once a minute, one after the other. Some read before and some
# after the pump changed over do not belong together, and the output then gives degree minutes that
# are far too shallow. So a jump away from the last reading is not believed until it has lasted
# longer than a round of readings. MEASURED in the same log, at every moment of the cycle: at most
# 65 in normal running, hot water included; up to 125 after a change-over from the supply alone,
# which rose 16 C in a minute; 187-255 where the debt had really dropped; and 289-478 where the
# values did not belong together.
# With the count of its electric heater nearly full (281-299 of 300) the pump adds to its own debt
# when the compressor starts to heat, and works it off again with the supply up to 17 C over its
# target. So a jump down is not believed while the supply is over its target, as long as the last
# reading is fresh. MEASURED three times on the same pump, 25-26 December 2026: 375-398 deeper in a
# minute.
IVT_JUMP_DM: Final = 150
IVT_JUMP_LASTS_MINUTES: Final = 2
IVT_TARGET_ROUNDING_C: Final = 0.5  # the pump gives its target supply in whole degrees

# One offset step is DEFAULT_CURVE_SENSITIVITY of supply. MEASURED on the same pump at 5 C outdoors:
# room settings of 20, 21 and 23 C gave a target supply of 37, 39 and 42 C, 1.7 C per degree of
# room setting, so a step is 0.9 C of it.
IVT_ROOM_DEGREES_PER_OFFSET: Final = 0.9
IVT_ROOM_SETTING_MIN: Final = 5.0  # C, the range and step the pump takes
IVT_ROOM_SETTING_MAX: Final = 30.0
IVT_ROOM_SETTING_STEP: Final = 0.5

# What the compressor does, by the status words of the integration: (heats the house, heats hot
# water). A start or a defrost does not say what it serves, nor does a word that is not here.
IVT_STATUS_ACTIVITY: Final[dict[str, tuple[bool, bool | None]]] = {
    "heating": (True, False),
    "dhw": (False, True),
    **dict.fromkeys(("startup", "defrost", "passive_defrost"), (True, None)),
    **dict.fromkeys(
        ("off", "idle", "shutoff", "cooling", "pool", "pool_heat", "alarm", "test_mode"),
        (False, False),
    ),
}

# DHW Recovery Time Estimation
# DM recovery rates based on heat pump efficiency at different outdoor temperatures
DM_RECOVERY_RATE_MILD: Final = 40.0  # DM/hour - Mild weather (>5°C), efficient heat pump
DM_RECOVERY_RATE_COLD: Final = 30.0  # DM/hour - Cold weather (0-5°C), moderate efficiency
DM_RECOVERY_RATE_VERY_COLD: Final = 20.0  # DM/hour - Very cold (<0°C), reduced efficiency
DM_RECOVERY_MAX_HOURS: Final = 12.0  # Maximum recovery time estimate (if longer, error condition)
DM_RECOVERY_SAFETY_BUFFER: Final = 20.0  # DM - Safety buffer above warning threshold

# Indoor temperature recovery estimation (used for test validation bounds)
INDOOR_TEMP_RECOVERY_MAX_HOURS: Final = 6.0  # Maximum recovery time for validation

# Space heating demand estimation (Nov 30, 2025)
# Used for DHW blocking decisions and heating demand display
# Uses actual power sensor reading (the sensor nibe_power)
SPACE_HEATING_DEMAND_HIGH_THRESHOLD: Final = 6.0  # kW - DHW blocking threshold
SPACE_HEATING_DEMAND_MODERATE_THRESHOLD: Final = 2.0  # kW - Display threshold
SPACE_HEATING_DEMAND_LOW_THRESHOLD: Final = 0.5  # kW - Display threshold
SPACE_HEATING_DEMAND_DROP_HOURS: Final = 2.0  # Conservative estimate for demand to drop

# THE EFFECT-TARIFF RATE THE SIMULATOR PRICES AGAINST - ILLUSTRATIVE, AND SOURCED.
#
# 81.25 is a real published figure (Ellevio, kr/kW/month) used so the simulation's SEK numbers are
# in a plausible range. It is an EXAMPLE, not a claim that this is what any given owner pays: effect
# charges are set per grid company, and there are thousands of DSOs.
#
# OPERATOR MODELS VARY, AND THAT VARIABILITY IS FINDING F-107 (owner-gated). Every DSO built its own
# model - different measurement windows, different hours, different prices, different rules about how
# many peaks per day count. On 13 March 2026 the government instructed Energimarknadsinspektionen to
# repeal the requirement to levy effect charges at all, precisely because the models had diverged;
# EIFS 2022:1 was repealed in June 2026 and Ei must propose a uniform model by 12 April 2027. Effect
# charges are NOT prohibited and several DSOs still levy them, so the feature is not dead - but no
# single operator's rules are baked in as fact here.
#     https://www.regeringen.se/pressmeddelanden/2026/03/krav-pa-inforande-av-effektavgifter-stoppas/
#     https://ei.se/konsument/anvand-el-smartare/elnatsavtal-med-effektavgift
SWEDISH_EFFECT_TARIFF_SEK_PER_KW_MONTH: Final = 81.25  # illustrative example rate, kr/kW/month

# THE OWNER'S TARIFF MODEL: A 15-MINUTE MEASUREMENT WINDOW.
#
# This is a CONFIGURATION, not a universal fact. The owner runs 15-minute intervals, and that is
# what this integration measures peaks over: the mean power across each quarter-hour. Operator
# models differ (F-107) - some bill the hour, some the quarter - so nothing here should be read as
# "the tariff bills the quarter" in general; it is "the owner's tariff bills the quarter".
#
# The quantity is the QUARTER-HOUR MEAN, not the instantaneous draw and not a sample count: HA's
# update cycle jitters, so a quarter's samples are unevenly spaced and their time-weighted mean is
# the quarter's mean power.
# The outdoor temperatures the DISPLAY COP curve is tabulated at, and the span it interpolates over.
# Nothing computes from that curve - the simulator takes COP from the datasheet rating points - it is
# a dashboard proxy: in a colder month the house asks for hotter water, which costs efficiency. The
# span runs from the warmest tabulated point (+7 C) to the coldest (-20 C), i.e. 27 K.
DISPLAY_COP_CURVE_TEMPS: Final = (7, 5, 0, -5, -10, -15, -20)
DISPLAY_COP_CURVE_COLD_C: Final = -20.0
DISPLAY_COP_CURVE_SPAN_K: Final = 27.0

BILLING_PERIOD_MINUTES: Final = 15
BILLING_PERIODS_PER_DAY: Final = 96
# The longest silence between two meter readings that still leaves a billing period MEASURED.
#
# The period mean extrapolates each reading forward until the next one arrives - right at the
# five-minute cadence, absurd across a blackout (a 9 kW reading stretched over most of an unwatched
# quarter-hour bills a peak that happened in no observed quarter).
#
# A LABELLED JUDGEMENT, NOT A CITATION. No standard says how much of a quarter must be seen. What is
# defensible is the direction: missing a real peak costs some protection, inventing one costs a
# month of throttling to defend a fiction - and the utility bills from ITS meter, not ours.
#
# At the 5-minute control cadence a fully observed 15-minute period holds three samples (the
# boundary reading, :05 and :10), so its longest internal gap is one update interval. Ten minutes -
# two update intervals - refuses a period that has lost MORE THAN HALF its samples (a single reading
# left standing across two-thirds of the quarter or more) while still tolerating one dropped cycle.
# It must stay strictly below BILLING_PERIOD_MINUTES, or a single-sample quarter (a 15-minute rest
# to the boundary) could never be refused and the rule would not bite.
MAX_BILLING_OBSERVATION_GAP_MINUTES: Final = 10

# BASELINE_PEAK_MULTIPLIER (1.176) was deleted. It manufactured an unoptimised baseline from the
# CURRENT peak - `baseline = peak * 1.176` - so the reported effect-tariff saving reduced to
# `0.176 * peak * tariff`: a higher peak reported MORE "savings", and the sensor could never read
# zero however badly the optimiser was doing. A baseline is now either MEASURED (from the quarters
# recorded while the optimisation switch is off, when the offset is held at 0.0) or absent, and an
# absent one reports no effect saving at all.

# Price-unit handling for savings math. GE-Spot preserves whatever display
# unit the user configured; savings must convert to the MAIN currency unit
# accordingly instead of assuming öre/kWh. Prefix match on the normalized
# (lowercase, spaceless) unit string; sub-units (öre, cents) divide by 100.
PRICE_SUBUNIT_PREFIXES: Final[tuple[str, ...]] = ("öre", "ore", "cent", "snt")
PRICE_MAINUNIT_PREFIXES: Final[tuple[str, ...]] = ("sek", "eur", "nok", "dkk", "€", "kr")

# Monthly calculation constants
DAYS_PER_MONTH: Final = 30.0  # Average days for monthly savings calculation
ORE_TO_SEK_CONVERSION: Final = 100.0  # Convert öre to SEK (1 SEK = 100 öre)

# Baseline tracking - exponential moving average weights
BASELINE_EMA_WEIGHT_OLD: Final = 0.8  # 80% weight on existing baseline
BASELINE_EMA_WEIGHT_NEW: Final = 0.2  # 20% weight on new observation

# Default heat pump power for savings estimation (system-specific, will vary)
# F750: typically 2-7 kW depending on outdoor temp and compressor frequency
DEFAULT_HEAT_PUMP_POWER_KW: Final = 4.0  # Mid-range estimate for average conditions

# Power estimation constants (moved from coordinator for shared reuse)
# Standby power when compressor not running
POWER_STANDBY_KW: Final = 0.1

# Temperature-based power multipliers for basic estimation
POWER_TEMP_VERY_COLD_THRESHOLD: Final = -10.0  # °C
POWER_TEMP_COLD_THRESHOLD: Final = 0.0  # °C
POWER_MULTIPLIER_VERY_COLD: Final = 1.3  # <-10°C
POWER_MULTIPLIER_COLD: Final = 1.1  # -10 to 0°C
POWER_MULTIPLIER_MILD: Final = 1.0  # >0°C

# Compressor frequency-based power estimation
# Based on typical NIBE F750/F2040 inverter compressor specifications:
# - Frequency range: 20-120 Hz (model-specific, see modulation_range in heat pump profiles)
# - 20 Hz (idle): ~1.5-2.0 kW
# - 50 Hz (mid): ~3.5-4.5 kW
# - 80 Hz (normal max): ~6.0-7.0 kW
# - 100-120 Hz (emergency/max): Higher output, reduced efficiency
# Compressor stress levels, as reported by CompressorHealthMonitor.assess_risk() - the compressor
# health sensor. No control decision reads them: a fixed frequency cannot say whether a compressor
# is saturated (an F750's top frequency moves with its airflow), CompressorSaturation can.
COMPRESSOR_RISK_HIGH: Final = "HIGH"  # >100 Hz for >15 min
COMPRESSOR_RISK_ELEVATED: Final = "ELEVATED"  # >80 Hz for >2 h
COMPRESSOR_RISK_NOTABLE: Final = "NOTABLE"
COMPRESSOR_RISK_WATCH: Final = "WATCH"
COMPRESSOR_RISK_OK: Final = "OK"

# CompressorSaturation (utils/compressor_monitor.py), the wear guard's trigger: degree minutes
# falling at ANTI_WINDUP_DM_DROPPING_RATE or faster through a DM_RATE_WINDOW_MINUTES window in which
# every reading sits at the maximum frequency the pump publishes (43123 F-series, 31043 S-series) -
# or, where it publishes none, at the highest level the frequency has sustained in a day, or a
# window at COMPRESSOR_HZ_MAX without the degree minutes gaining. With headroom a NIBE inverter
# climbs instead: the owner's F750 answers a fall of 6-10 DM in a five-minute cycle with about +7 Hz
# in the next one. ASSUMED; closed loop on two fits of the owner's F750, Jan-Feb 2026, against a
# saving of 125 / 97 SEK: a band of 8 Hz or a window of 20 or 45 min moves cost by under 7 SEK, a
# band of 3 Hz gives up 4-20 SEK and six hours of memory 4-15 SEK.
COMPRESSOR_SATURATION_MEMORY_HOURS: Final = 24  # how long a sustained ceiling is remembered
COMPRESSOR_SATURATION_BAND_HZ: Final = 5.0  # how close to that ceiling counts as at it

# THE IMMERSION GUARD (DecisionEngine._limit_for_immersion). While a measured room is at or above
# its mode's floor it needs no heat, so the offset may not drive degree minutes to where the pump
# starts its immersion heater: as the pump has shown it (THE IMMERSION START), until then the model
# profile's factory immersion_start_dm. From IMMERSION_GUARD_ENGAGE_DM above that start DM may fall
# only toward the hold point IMMERSION_GUARD_HOLD_DM above it, at (DM - hold point) /
# IMMERSION_GUARD_APPROACH_HOURS per hour, and must rise back from below it. The cap follows the
# supply both ways in whole offset steps of DM_PER_HOUR_PER_OFFSET_STEP, judged on readings taken
# outside hot water at the register as it is now, once they span IMMERSION_GUARD_MIN_SPAN_MINUTES;
# within IMMERSION_GUARD_FADE of the floor it hands back to the layers. Closed loop on the owner's
# F750 + slab (slider 1.2, target 21 C), four plant fits, Oct 18 2025 - Apr 30 2026, with the
# ladder's room floor and the capacity shortfall (since removed), per season against
# PRICE_OFFSET_DEEPEST_CUT alone: heating cost comfort 4766 -> 4705 SEK, balanced 4769 -> 4642,
# savings 4772 -> 4372, cheaper on every fit; immersion heat 274 -> 244, 276 -> 213, 278 -> 43 kWh;
# offset reversals 1616 -> 1150, 1678 -> 1160, 1684 -> 1143 - the guard reading the F750 profile's
# -700 where the plant starts at the owner's -1450. ASSUMED the hold and engage depths and the
# approach time. It guards a pump short of capacity too: the capacity shortfall, which stood the
# guard down and cut nothing below 0 where the pump had held its DM at its immersion start for
# three hours, was removed on 2026-11-24. Closed loop on the owner's F750 + slab, four fits summed
# over Oct 18 - Dec 30, Jan-Feb and Mar-Apr (balanced, tolerance 1.5, target 20.5): heating
# 17819.8 -> 17690.9 SEK, immersion heat 666.0 -> 588.7 kWh, hours below 20.0 C 63.6 -> 64.6. The
# repository simulator's F2040 in nordic_coldsnap_jan2024 burns 1.25 -> 6.75 kWh of immersion heat
# (a known red).
IMMERSION_GUARD_HOLD_DM: Final = 200.0  # DM above the immersion start
IMMERSION_GUARD_ENGAGE_DM: Final = 500.0  # DM above the immersion start
IMMERSION_GUARD_APPROACH_HOURS: Final = 2.0
IMMERSION_GUARD_FADE: Final = 0.2  # °C above the room's floor
IMMERSION_GUARD_MIN_SPAN_MINUTES: Final = 15
# In an ordinary pause (the profile's compressor_start_dm) DM may reach the hold point in no less than
# the guard needs to answer a changed offset: one update to the first reading, the span, and one more
# update, as readings a hair less than five minutes apart fall short of the span.
IMMERSION_GUARD_PAUSE_HOURS: Final = (
    IMMERSION_GUARD_MIN_SPAN_MINUTES + 2 * UPDATE_INTERVAL_MINUTES
) / 60
# Degree minutes per hour that one offset step moves while the supply holds: DM integrates the gap
# between the supply and S1 every minute, and one step moves S1 by the curve sensitivity.
DM_PER_HOUR_PER_OFFSET_STEP: Final = DEFAULT_CURVE_SENSITIVITY * 60

# THE IMMERSION START (utils/immersion_start.py). Where the pump switches its immersion heater on
# while the compressor heats the house, seen in the immersion heater's power reading (43084
# F-series, 31028 S-series), and before its first start the deepest DM it held for two readings with
# the immersion heater off: the immersion guard reads it in place of the model profile's factory
# immersion_start_dm. The owner's F750 (start compressor -250, start diff
# additional heat 1200: -1450) in Home Assistant's hourly statistics, 2025-10-28 to 2026-10-28: of
# the 351 hours in which its immersion heater switched on, the 25 without a hot-water charge (BT6
# rising 1 C or more) all reached DM -1441 or deeper, at its first steps (0.5-1.5 kW); the 326 with
# one began anywhere from DM +100 to -1731. With its outdoor average (40067) above its "stop
# additional heat" (+1 C) the immersion heater stayed off and DM held between -1442 and -1450 (44
# hours). The 25 came 2-7 a month, November to March, so IMMERSION_START_MEMORY follows a start
# moved deeper within about a winter month, and one moved shallower at the next start. ASSUMED
# IMMERSION_START_MAX_GAP_MINUTES: readings of consecutive cycles, or with one failed read between.
# Closed loop on the owner's F750 + slab (the plant starts at -1450), four plant fits, Oct 18 2025 -
# Apr 30 2026, learning from nothing on Oct 18: the start in force ended the autumn at -1096 ..
# -1458 and every winter and spring at -1442 .. -1478, the depth held off never past -1450. Per
# season against the factory -700: heating cost comfort 4705 -> 4684 SEK, balanced 4642 -> 4626,
# savings 4372 -> 4501; hours below 20.5 C 16.1 -> 6.3, 17.3 -> 7.2, 102.8 -> 30.5; immersion heat
# 244 -> 211, 213 -> 169, 43 -> 83 kWh; savings mode's coldest moment 18.7 -> 19.6 C. Told -1450
# instead (a setting): 4706, 4628 and 4504 SEK.
IMMERSION_START_MEMORY: Final = 5  # starts remembered
IMMERSION_START_MAX_GAP_MINUTES: Final = 2 * UPDATE_INTERVAL_MINUTES

# THE NIBE S735 (models/nibe/s735.py): the S735-7, from its installer manual IHB EN 2647-4 (M13212,
# S735 Stainless 3x400 V, 3x230 V), "Technical specifications". "Output data according to EN 14511",
# its footnotes 2, 4 and 6, at A20(12) - 20 C extract air: the condition, flow temperature (C),
# heating output PH (kW), COP and exhaust airflow (m3/h). NIBE's S735 data sheet (CIL EN 2218-1,
# M12836) prints the same three figures.
S735_EXTRACT_AIR_C: Final = 20.0
S735_EN14511_POINTS: Final = (
    (
        "A20(12)W35, exhaust airflow 25 l/s (90 m3/h) min. compressor frequency",
        35.0,
        1.16,
        3.90,
        90.0,
    ),
    (
        "A20(12)W35, exhaust airflow 70 l/s (252 m3/h) min. compressor frequency",
        35.0,
        1.57,
        5.19,
        252.0,
    ),
    (
        "A20(12)W45, exhaust airflow 70 l/s (252 m3/h) max. compressor frequency",
        45.0,
        5.37,
        2.55,
        252.0,
    ),
)
S735_PDESIGNH_KW: Final = 6.0  # "Rated heating output (Pdesignh)"
# "Max power, immersion heater (factory setting)": 9.0 (9.0) kW in the stainless and enamel
# 3x400 V versions, 6.5 (6.5) in the copper and 1x230 V ones (IHB SV 2647-4, IHB EN 2647-3), whose
# rating points are the same. Only the power-plausibility ceiling reads it, so the larger stands.
S735_IMMERSION_HEATER_KW: Final = 9.0
S735_SUPPLY_MAX_C: Final = 70.0  # heating medium "Max temperature", compressor and additional heat
S735_SUPPLY_MIN_C: Final = 20.0  # the lowest that menu 1.30.4 "Lowest supply heating" accepts
# NIBE publishes no compressor frequency range for the S735: this is the span its menu 7.1.3.1
# ("Block freq") lets an installer block, start 15-92 Hz and stop 18-95 Hz.
S735_BLOCK_FREQ_HZ: Final = (15, 95)
# An S-series pump starts its immersion heater "Relative DM start additional heat" below "Start
# compressor" (menu 7.1.10.3). The S735 manual gives both, with the S1155's setting ranges, but no
# factory value; the S1155's own register export has them: DM_THRESHOLD_START and this one.
S_SERIES_RELATIVE_DM_START_ADDITIONAL_HEAT: Final = 400

# THE IVT AIRX 409 (models/ivt/airx_409.py). Rating points "enligt EN 14511" from IVT's product
# sheet "IVT AirX 400", April 2018; the sheet of December 2021 prints the same figures. The
# condition, outdoor and flow temperature (C), heating output (kW) and COP.
# https://www.lundgrensvvs.com/wp-content/uploads/2019/03/air-x-.pdf
# https://ivtcenter.se/wp-content/uploads/2021/12/Produktblad_AirX400400s.pdf
IVT_AIRX_409_EN14511_POINTS: Final = (
    ("+7/35, 40% kompressoreffekt", 7.0, 35.0, 3.13, 5.09),
    ("-7/35, 100% kompressoreffekt", -7.0, 35.0, 7.61, 2.64),
)
# Tbiv, average climate at 55 C: Bosch's product data 6720868863 (2020/04) for the CS7000iAW 9
# OR-S, the same unit under Bosch's name.
IVT_AIRX_409_TBIV_C: Final = -10.0
# IVT's service manual 6 720 811 061 (2014/06): "Maxtemperatur på framledning, enbart värmepump"
# (table 5) and the electric heater of the indoor unit, 3/6/9 kW (table 4).
IVT_AIRX_409_SUPPLY_MAX_C: Final = 62.0
IVT_AIRX_409_IMMERSION_HEATER_KW: Final = 9.0
# IVT publishes no lowest speed: 16 % is the lowest that the measured pump has run at.
IVT_AIRX_409_SPEED_RANGE_PCT: Final = (16, IVT_SPEED_MAX_PCT)
# ASSUMED, the end of the controller's scale, 100 %: the pump starts its heater by a count of its
# own (the manual's table 24: a delay of 0-900 K x min, no factory value), and no start while it
# heats the house has been seen. After a hot-water charge it held -706 with the heater off.
IVT_AIRX_409_IMMERSION_START_DM: Final = -100 / IVT_OUTPUT_PER_DEGREE_MINUTE
# The compressor starts at 45 % of the controller's output (see IVT_OUTPUT_PER_DEGREE): at -300 with
# the supply at its target, earlier the further it is below. MEASURED 24-26 December 2026: 15 pauses
# in heating ended at -229 to -250 and touched -255 to -263 before the heat came.
IVT_AIRX_409_COMPRESSOR_START_DM: Final = -45 / IVT_OUTPUT_PER_DEGREE_MINUTE

COMPRESSOR_HZ_MIN: Final = 20  # Minimum operating frequency
COMPRESSOR_HZ_MAX: Final = 120  # Maximum operating frequency (NIBE F-series inverter)
COMPRESSOR_HZ_RANGE: Final = 100  # 120-20 = operating range
COMPRESSOR_POWER_MIN_KW: Final = 1.5
COMPRESSOR_POWER_RANGE_KW: Final = 5.0  # 6.5-1.5
COMPRESSOR_POWER_MAX_KW: Final = 6.5

# Temperature factor for compressor power estimation
COMPRESSOR_TEMP_EXTREME_COLD_THRESHOLD: Final = -15.0
COMPRESSOR_TEMP_COLD_THRESHOLD: Final = -5.0
COMPRESSOR_TEMP_COOL_THRESHOLD: Final = 0.0
COMPRESSOR_TEMP_FACTOR_EXTREME_COLD: Final = 1.3
COMPRESSOR_TEMP_FACTOR_COLD: Final = 1.2
COMPRESSOR_TEMP_FACTOR_COOL: Final = 1.1
COMPRESSOR_TEMP_FACTOR_MILD: Final = 1.0


class QuarterClassification(StrEnum):
    """Price period classification based on spot prices.

    Can represent hourly or 15-minute (quarterly) periods depending on price data granularity.

    Classifications (Dec 8, 2025):
        VERY_CHEAP: Bottom 10% (P10) - Exceptional prices, aggressive pre-heating
        CHEAP: 10-25% (P10-P25) - Good prices, moderate pre-heating
        NORMAL: 25-75% (P25-P75) - Average prices, maintain
        EXPENSIVE: 75-90% (P75-P90) - High prices, reduce heating
        PEAK: Top 10% (P90+) - Critical prices, maximum reduction
    """

    VERY_CHEAP = "very_cheap"  # Bottom 10% - exceptional prices
    CHEAP = "cheap"  # 10-25% - good prices
    NORMAL = "normal"
    EXPENSIVE = "expensive"
    PEAK = "peak"


# Classifications that benefit from heating boosts (pre-heating opportunities)
# Used by price_layer and volatile_helpers to determine when to boost heating
BENEFICIAL_CLASSIFICATIONS: Final = frozenset(
    [QuarterClassification.VERY_CHEAP, QuarterClassification.CHEAP]
)


# SOURCED: NIBE F2040-8 compressor peak output, kW. Nominal EN14511 COP loads are separate.
# https://installer.nibe.eu/download/18.6e8729fc184415ed12a11b1/1668080270988/2040%208%20kw%20output%20data.pdf
# Columns are supply temperatures; rows are outdoor temperatures. Outside this measured grid,
# the simulator clamps to an edge and reports that extrapolation; no cold-end peak map is claimed.
# ASSUMED: linear interpolation and edge hold. Extrapolation sensitivity is measured in
# scripts/simulation/README.md; the cold-weather comfort verdict changes at 70% of the held edge.
F2040_CAPACITY_FLOW_TEMPS_C: Final = (25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0)
F2040_PEAK_CAPACITY_KW: Final = (
    (-7.0, (7.7, 7.7, 7.7, 7.6, 7.6, 7.3, 6.9)),
    (-6.0, (8.0, 7.9, 7.9, 7.9, 7.9, 7.5, 7.0)),
    (-5.0, (8.2, 8.2, 8.2, 8.2, 8.2, 7.7, 7.1)),
    (-4.0, (8.4, 8.4, 8.4, 8.5, 8.5, 7.9, 7.2)),
    (-3.0, (8.6, 8.6, 8.7, 8.7, 8.8, 8.0, 7.3)),
    (-2.0, (8.8, 8.8, 8.9, 9.0, 9.1, 8.2, 7.3)),
    (-1.0, (6.0, 6.1, 6.2, 6.2, 6.3, 6.3, 6.2)),
    (0.0, (6.2, 6.3, 6.4, 6.5, 6.6, 6.4, 6.3)),
    (1.0, (6.4, 6.5, 6.6, 6.7, 6.8, 6.7, 6.6)),
    (2.0, (6.5, 6.7, 6.8, 6.9, 7.1, 7.0, 6.8)),
    (3.0, (7.1, 7.2, 7.3, 7.4, 7.4, 7.3, 7.2)),
    (4.0, (7.6, 7.7, 7.7, 7.8, 7.8, 7.7, 7.5)),
    (5.0, (8.2, 8.2, 8.2, 8.2, 8.2, 8.0, 7.9)),
    (6.0, (8.8, 8.8, 8.7, 8.7, 8.6, 8.4, 8.2)),
    (7.0, (9.4, 9.3, 9.2, 9.2, 9.1, 8.8, 8.6)),
)

# SOURCED: NIBE Belgian price catalogue, April 2025, F2040-8 heating-output range at A7/W35:
# minimum 2.5 kW. The UK peak grid remains a separate source; this is not its maximum output.
# https://www.nibe.eu/download/18.712dd4e31961ba0902e13d/1753783195714/NIBE%20Prijscatalogus%20BE-fr%201%20april%202025.pdf
# ASSUMED: transfer to the UK peak-output profile and a constant floor away from A7/W35;
# this is not a measured minimum-output operating map.
F2040_MIN_HEAT_OUTPUT_KW: Final = 2.5
