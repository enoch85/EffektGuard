# Architecture overview

EffektGuard reads entities that other integrations publish (a NIBE or [IVT](../IVT.md) heat pump,
GE-Spot prices, a weather forecast) and writes one thing: the heating-curve offset, on an IVT as a
room setting. It calls no external API. The hot-water optimizer adds one switch (NIBE temporary lux,
IVT extra hot water), the airflow optimizer another (increased ventilation, F750/F730 only).

## Data flow

```mermaid
flowchart LR
    SRC["pump, price and weather entities"] --> AD["adapters"]
    AD --> CO["coordinator<br/>every 5 min at XX:10"]
    CO --> DE["decision engine<br/>nine layers"]
    DE --> GATE["volatility gate<br/>integer offset"]
    GATE --> REG["NIBE offset number<br/>register 47011,<br/>or IVT room setting"]
    CO --> DHW["DHW optimizer<br/>temporary-lux switch"]
    CO --> AIR["airflow optimizer<br/>ventilation switch"]
    CO --> ENT["climate, sensors, switches"]
```

## The nine layers

Each returns an offset, a weight and a reason. The engine runs them in this order:

| Layer | Code | What it does |
|---|---|---|
| Safety | `DecisionEngine._safety_layer` | Room below the safety floor (18 °C by default): +10 at full weight. Needs a room reading |
| Thermal debt | `EmergencyLayer` | T1-T3: raises while the room is below its floor. Past DM -1500 (EMERGENCY): floors the offset at 0 unless the room is above its band, and raises nothing itself. Anti-windup |
| Proactive | `ProactiveLayer` | Z1-Z5: smaller, earlier raises as degree minutes start to fall |
| Peak | `EffectManager` | Lowers the offset near a new monthly power peak |
| Learned pre-heat | `ThermalStatePredictor` | Raises ahead of a room that a forecast proven on later hours puts under its target; silent otherwise |
| Weather compensation | `WeatherCompensationLayer` | Supply temperature from the outdoor temperature (EN 442 emitter law) |
| Weather pre-heat | `WeatherPredictionLayer` | Heats ahead of a colder day, earlier for a heavy house |
| Price | `PriceAnalyzer` | Classifies the 15-minute prices: up when cheap, down when expensive, extra before a jump |
| Comfort | `ComfortLayer` | Pulls the room back to its band; a room far too warm wins at full weight |

## Modules

All paths under `custom_components/effektguard/`.

| Path | Role |
|---|---|
| `coordinator.py` | The 5-minute control loop; the only place that writes to the pump |
| `adapters/base.py`, `adapters/nibe_adapter.py`, `adapters/ivt_adapter.py` | Read and write the pump's entities: what every brand shares, and what is NIBE's or IVT's own |
| `adapters/gespot_adapter.py`, `adapters/weather_adapter.py` | Read the price and weather entities |
| `optimization/decision_engine.py` | Runs the nine layers and aggregates them into one offset |
| `optimization/thermal_layer.py` | `EmergencyLayer` (T1-T3, anti-windup, the EMERGENCY floor) and `ProactiveLayer` (Z1-Z5) |
| `optimization/climate_zones.py` | `ClimateZoneDetector`: degree-minute thresholds from latitude and outdoor temperature |
| `optimization/effect_layer.py` | `EffectManager`: monthly peaks and peak protection |
| `optimization/price_layer.py` | `PriceAnalyzer`: price classification and the spot-price vote |
| `optimization/weather_layer.py` | `WeatherCompensationLayer` (EN 442 emitter law) and `WeatherPredictionLayer` (pre-heat) |
| `optimization/prediction_layer.py`, `optimization/adaptive_learning.py`, `optimization/weather_learning.py` | Learned pre-heat, thermal-model learning, weather patterns |
| `optimization/comfort_layer.py` | `ComfortLayer`: the room against its band |
| `optimization/dhw_optimizer.py` | Hot-water scheduling through the temporary-lux switch |
| `optimization/airflow_optimizer.py` | Exhaust-air ventilation (F750/F730) |
| `utils/offset.py`, `utils/volatile_helpers.py` | The integer the register receives; the volatility gate |
| `models/` | Heat pump profiles: F730, F750, F1155, F1255, F2040, S1155, S735, AirX 409 |
| `climate.py`, `sensor.py`, `switch.py`, `services.yaml` | The Home Assistant entities and services |
| `const.py` | Every numeric value |

## How the pieces are wired

- `__init__.py` builds the adapters (the pump's by the model's manufacturer), a `PriceAnalyzer`, an
  `EffectManager`, a `ThermalModel` from the thermal-mass option, and the `DecisionEngine`, which
  creates its own layers.
- The coordinator creates the learning objects (`ThermalStatePredictor`, `AdaptiveThermalModel`,
  `WeatherPatternLearner`); after that the engine's `thermal` is the `AdaptiveThermalModel`, set
  to the owner's thermal mass. What it learns does not change it.
- The DHW scheduler receives the engine's `emergency_layer` and `price`, so hot water is blocked
  by the same degree-minute thresholds (`should_block_dhw`: T2 or worse, or past -1500).
- Options are hot-reloaded (`async_update_config`); changing an entity goes through
  *Reconfigure*, which reloads the entry.

## Facts worth knowing

- Nothing is a fixed threshold: `ClimateZoneDetector` derives the degree-minute band from Home
  Assistant's latitude and the current outdoor temperature, and `thermal_layer.py` tightens it for
  slow emitters (concrete x1.3, timber x1.15, radiators x1.0). Tables in
  [docs/CLIMATE_ZONES.md](../CLIMATE_ZONES.md).
- The ladder is Z1 to Z5, then T1 to T3, then EMERGENCY past DM -1500, which floors the offset at
  0 unless the room is above its band, and raises nothing itself. There is no WARNING or CAUTION
  tier.
- A layer at weight 1.0 wins outright; otherwise the weighted average, with the thermal-debt
  special cases in [08](08_layer_priority_system.md).
- Learning observes hourly into a 28-day window. The learned pre-heat raises only on a room
  forecast that has proven itself on the later half of it ([06](06_learning_integration.md)).
- Airflow optimization exists for the F750/F730 only and is off by default; see
  [11](11_airflow_optimization.md).

## The documents

- [01_normal_optimization_cycle.md](01_normal_optimization_cycle.md): the 5-minute cycle
- [02_emergency_thermal_debt.md](02_emergency_thermal_debt.md): the degree-minute ladder
- [03_effect_tariff_protection.md](03_effect_tariff_protection.md): monthly peaks
- [04_weather_preheating.md](04_weather_preheating.md): pre-heating before a colder day
- [05_spot_price_optimization.md](05_spot_price_optimization.md): price classification
- [06_learning_integration.md](06_learning_integration.md): learning
- [07_manual_override_services.md](07_manual_override_services.md): services
- [08_layer_priority_system.md](08_layer_priority_system.md): aggregation
- [10_adaptive_climate_zones.md](10_adaptive_climate_zones.md): climate zones
- [11_airflow_optimization.md](11_airflow_optimization.md): exhaust-air ventilation
