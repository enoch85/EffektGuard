# Learning

Three learners record data: every control cycle, every hour and once a day. Little of what they
learn steers the pump, and what does is listed here. The learned pre-heat raises only on a room
forecast that has proven itself on later hours.

```mermaid
flowchart LR
    C["Coordinator cycle<br/>every 5 min"]
    C --> P["ThermalStatePredictor<br/>24 h of 5-min snapshots"]
    C -->|hourly| A["AdaptiveThermalModel<br/>28 days of hourly observations"]
    C -->|daily| W["WeatherPatternLearner<br/>one pattern per day"]
    P --> T["Indoor and outdoor trend<br/>damping, Peak, Weather Pre-heat, airflow"]
    A -->|forecast proven on later hours| L["Learned Pre-heat"]
    W --> U["Unusually cold forecast<br/>Math WC margin and weight"]
```

## The three learners

| Learner | Records | Produces | Reaches control |
|---|---|---|---|
| `AdaptiveThermalModel` (`adaptive_learning.py`) | room, outdoor and the offset the pump held, once an hour (`LEARNING_OBSERVATION_INTERVAL_MINUTES`), only with a measured room; rolling 672 = 28 days | the room forecast (`thermal_forecast.py`) | the `Learned Pre-heat` layer, once the forecast has proven itself |
| `ThermalStatePredictor` (`prediction_layer.py`) | indoor, outdoor, offset, flow, DM every cycle, and whether the room was measured; 24 h window | indoor trend from measured rooms only, outdoor trend | trend damping, the `Peak` layer's prediction, `Weather Pre-heat`, airflow |
| `WeatherPatternLearner` (`weather_learning.py`) | one pattern per day from the first 24 forecast hours, keyed by month and week | typical weather for the date (the zone's seasonal defaults until data exists); `detect_unusual_weather` | an unusually cold forecast adds 1.0 or 1.5 °C to the `Math WC` safety margin and 0.15 to its weight ([10](10_adaptive_climate_zones.md)) |

The predictor counts its history in control cycles, not samples. A snapshot is dated when the
pump was read and belongs to the five-minute cycle that read it (cycles start at :00:10, :05:10,
..., `UPDATE_ALIGNMENT_SECONDS`), however late in it; a second reading in a cycle replaces the
first, and older arrivals are ignored. One missed cycle (`PREDICTION_MAX_MISSED_CYCLES`) is
allowed between two readings and before the cycle running now; two are not. The trends use only
the continuous, recently reported suffix. Snapshots dated after now are dropped on restore, and
dropped when a reading arrives behind them, so a clock that ran ahead cannot keep the present out.
Elapsed time is counted on the absolute timeline across clock changes.

## The room forecast

`fit_forecast` predicts the room a number of hours ahead from three things: the room now, the mean
outdoor temperature over those hours, and the mean offset the pump holds over them. Its constant
holds the pump's own curve and the house's free heat, so offset 0 means the curve, not no heat.

The offset is the one the pump held, not a reading. The coordinator follows the register on every
control cycle: the time between two reads counts at the value left after the first, and only when
the second read confirms that value with at most `PREDICTION_MAX_MISSED_CYCLES` cycles unread in
between. Each observation stores the time-weighted mean over the hour it ends
(`applied_offset_mean`). An hour with an unconfirmed value or a longer gap, the first hour after a
restart, and every observation stored before the mean existed have none. Over the hours ahead of
an origin each hour's mean counts for as long as that hour really was: a read lands anywhere in
its control cycle, so an hour is 55 to 65 minutes.

The earlier half of the history fits the forecast and the later half scores it, without refitting.
Only the unbroken hourly run that ends at the newest observation is used, and only origins whose
target lies that many real hours later with every hour in between followed. The score is the
share of "the room stays as it is"'s squared error the forecast removes on the later half. It
needs 96 observations (`LEARNING_MIN_OBSERVATIONS`, 4 days) and a full day of scored origins. After
an update from a version that stored no held offsets, new hours have to fill the earlier half of
the window before a forecast can be fitted at all. A history that does not end now gives no
forecast: once its newest observation is older than an hour plus the allowed gap
(`PREDICTION_MAX_SAMPLE_GAP_MINUTES`), an observation made now would not continue it, and one
dated after now was written by a clock that ran ahead.

## When the learned pre-heat raises

`ThermalStatePredictor.evaluate_layer` asks the forecast for the room half the owner's horizon
ahead (below) with the offset held at 0, from the room now and the weather forecast for those
hours. It raises when all of this holds:

- the forecast's score is `LEARNING_CONFIDENCE_THRESHOLD` (0.7) or more;
- the room, the mean forecast temperature and offset 0 are each inside what the fit saw;
- the room comes out under the target by more than the forecast's largest miss on the later half
  plus a comfort threshold for the outdoor temperature (0.5, 0.7 or 1.0 °C);
- the compressor is not flat out (`CompressorSaturation`'s verdict, or the pump at the maximum
  frequency it publishes): a raise adds no heat there;
- no thermal-debt recovery tier and no anti-windup is active, and Weather Prediction is on.

The raise is the remaining shortfall divided by the fitted response to a held degree, at most the
cap for that temperature (3.0, 2.5 or 2.0 °C) and at most the highest mean offset the fit saw held.
It votes at weight 0.65, and its vote never lowers the layers' result: when the other layers already
average to as much, it stands aside instead of pulling the result down.

That is a promise about the vote, not about the register. The steps after the vote treat the
result as any layer's: the safety, comfort, peak, immersion and compressor guards apply, the
volatility gate holds a change of 2 °C or more back towards or across zero for 45 minutes, and the
immersion guard's cut passes that gate. At those edges a larger ask can reach the pump later, or
leave the register lower, than a smaller one would.

A proven forecast predicts one measured house in the conditions it has seen. It is not evidence
of a saving.

## The look-ahead follows the owner's setting

`__init__.py` hands the engine the `AdaptiveThermalModel` as its thermal model, set to the owner's
thermal mass. Nothing learned changes it.

- `thermal_mass` sets the `Spot Price` look-ahead (`PRICE_FORECAST_BASE_HORIZON` 5 h × thermal
  mass). The DM thermal-mass buffer reads `heating_type`, fixed from the configured thermal mass
  when the engine starts.
- `get_prediction_horizon()` comes from the same setting (`prediction_horizon_for`, shared with
  `ThermalModel`): 48 h from 1.5, 12 h from 1.2, 6 h below. The learned pre-heat looks half of
  that ahead. The `Weather Pre-heat` horizon uses the same mapping, fixed when the engine starts.

## Storage

`Store(hass, 1, "effektguard_learned_data.<entry id>")`: saved at most hourly when something changed, and on
shutdown. The predictor and the price-timing comparison also have a save of their own, at most every
5 minutes. Keys: `version`,
`last_updated`, `last_offset`, `thermal_model` (the thermal mass, the full bounded hourly
observation window, and `learned_parameters` from older versions, kept but not used), `thermal_predictor`, `weather_patterns`, `weather_summary`, `dhw_state`,
`immersion_start`, `price_comparison`.

A restart restores the hourly history and its observation timestamp, the predictor's snapshots
and the weather patterns. The room forecast is fitted again from the same history; the owner's
current thermal mass setting still takes precedence. Keys an older version stored
and this one no longer reads are ignored. If one key cannot be read, the others are
still restored. A start that ends before it has read the file does not save over it.

Every setup has this file and one for the month's peaks, `effektguard_state.<entry id>`. Removing
EffektGuard deletes both. A cycle that ends after that saves once more and leaves a file. A new setup
never reads it. A setup made with v1.0.2 or older keeps its two files without an id, which all setups
shared then (`utils/stored_as.py`).
