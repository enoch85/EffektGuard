# User guide

The details behind the [README](../README.md).

## What you need, and why

| You need | Without it |
|---|---|
| Home Assistant 2026.11 or newer | Not supported |
| Your heat pump in Home Assistant: [MyUplink](https://www.home-assistant.io/integrations/myuplink/), [nibe_heatpump](https://www.home-assistant.io/integrations/nibe_heatpump/) (turn on its entities) or [Modbus](https://www.home-assistant.io/integrations/modbus/) ([how](LOCAL_MODBUS.md)). An IVT: [Bosch/Buderus Home Comfort](IVT.md) | Nothing works |
| A model profile: NIBE F730, F750, F1155, F1255, F2040, S1155 or S735, any size, or IVT AirX 409 | Pick the closest of the same brand |
| [GE-Spot](https://github.com/enoch85/ge-spot), which gets prices from Nord Pool, ENTSO-E and others | No price optimization |
| A weather entity with an hourly forecast: Met.no (comes with Home Assistant), SMHI, OpenWeatherMap, AccuWeather or others (optional) | No heating ahead of a colder day |
| A whole-house power meter (optional) | Peak protection uses the pump's current readings, if it has them |

Turn off the pump's own price control, or the two fight. On a NIBE it is Smart Control in myUplink
(`switch.<pump>_smart_control`).

## Install

- Marketplace (Home Assistant 2026.11 and newer): the first button in the README. Download, restart.
- By hand: copy `custom_components/effektguard/` into your `custom_components/` folder and restart.

Then add it with the second button, or Settings → Devices & services → Add integration →
EffektGuard.

## Setup

The setup asks five things and finds the rest itself:

1. Pump model: F750 by default.
2. Offset entity: the setting that shifts the pump's heating curve. On a NIBE F-series it is
   register 47011, for example `number.heat_offset_s1_47011`. On an IVT it is the room setting,
   and you give its [base](IVT.md#the-base-setting) too.
3. Price sensor: GE-Spot's current price, and whether to follow the price.
4. Weather entity (optional), and whether peak protection is on.
5. More sensors: degree minutes, the power meter (yours to pick: the one for the whole house), the
   hot-water boost switch (on nibe_heatpump an `input_boolean` helper for its select), extra room
   sensors and how to combine them, and manual picks if it found the wrong ones.

To change something later, go to Settings → Devices & services → EffektGuard:

| To change | Click |
|---|---|
| Mode, tolerance, safety floor, house, hot water, ventilation | The gear icon (see [Settings](#settings)) |
| An entity or the pump model | ⋮ → Reconfigure |
| Price optimization or peak protection | Their switches on the EffektGuard device |

## The thermostat

<img src="images/thermostat-and-switches.png" alt="The EffektGuard thermostat and switches" width="520"/>

`climate.effektguard` is the day-to-day control. The entity names in these docs are the English
ones: a new install names them in Home Assistant's language.

| Choose | What happens |
|---|---|
| Target | Your room temperature, 18.5-25 °C, or down to 15.5 °C if you lower the [safety floor](#settings) |
| Heat | On |
| Off | Paused: EffektGuard keeps the heat setting at 0, the pump's normal curve, and does nothing else, not even safety |
| Preset none, comfort, eco | Balanced, Comfort or Savings [mode](#settings) |
| Preset away | Savings, 3 °C below your target (never below the lowest target). The thermostat keeps showing your target, and hot water is unchanged |

To see why it did something, look at `sensor.effektguard_optimization_reasoning`: each part's vote,
how much it counts, and why. `Spot Price +3.5@0.80 (very cheap night → +1.7, price +71% in 2h →
pre-heat +2.0, room 0.7°C over → -0.2)` asks for +3.5 °C and counts 0.80. Its details show one part
per line. After a restart it waits a cycle or two before changing anything.

Disabling or removing EffektGuard puts the pump back on its normal curve, as Off does. If you remove
it, the next setup starts from zero: this month's peaks, the price-timing comparison and all it has
learned about your house are gone. Disabling keeps them.

## Settings

Under the gear icon:

| Setting | Range (default) | What it does |
|---|---|---|
| Mode | Comfort, Balanced, Savings (Balanced) | Comfort keeps the room at your target or above, and follows the price least. Balanced may let it dip about 0.2 °C below your target to save more. Savings may let it dip about 1 °C below, or only to the safety floor if that is higher, and follows the price most |
| Tolerance | 0.5-3.0 (0.5) | How far the room may drift to save money: 0.4 × this value, but no more than 0.3 °C above your target. Higher also makes the price steps bigger, from 20 % (0.5) to 100 % (3.0), but a price never takes more than 2 °C off |
| Safety floor | 15-18 °C (18) | Below it, EffektGuard calls for full heat. Lower it to keep the house cooler than 18.5 °C: the lowest target is 0.5 °C above it |
| Thermal mass | 0.5-2.0 (1.0) | Your house. 1.5 or more is a concrete slab, 1.2 or more timber floor heating |
| Hot water | Target 45-60 °C (50), amount 1-30 min (5, NIBE only), ready at 07:00 and 18:00 | See [Hot water](#hot-water) |
| Ventilation | Normal 100-300, boosted 150-400 m³/h (150, 252) | NIBE F750 and F730 only. A boost you turn on yourself is left alone. Turn one of EffektGuard's off, and it starts none for 15 minutes. To take it over instead, turn it on again once Home Assistant shows it off |

Switches on by default: Enable Optimization, Price Optimization, Peak Protection, Weather
Prediction. Off by default: Hot Water Optimization, Airflow Optimization.

Learned pre-heating adds heat only once its room forecast has proven itself on your own house.
Measured temperature trends and weather-based control continue to operate.

## How it decides

Every 5 minutes it sets the heat, in whole degrees, from:

- Price: more heat when power is cheap, less when it is expensive. Extra before a price jump (in a
  heavy house only at cheap times), less before a drop, least at the most expensive times. The
  extra heat fades out before the pump has to run fast for it: a fast pump gets the least heat from
  each kWh. When power costs nothing or less, it heats in full. An outdoor-air heat pump (F2040,
  AirX 409) keeps its extra heat: it needs it for the colder hours.
- A warm room at expensive times: when the room is 0.1 °C or more above your target, power is
  expensive, cheaper power comes within 4 hours, and the weather forecast warms 1 °C or more within
  6 hours, it turns the heat right down until the cheaper hours, or until the room has cooled to
  that level. The heat already in the floor and the warmer day keep the room up meanwhile.
- Warmer weather: with radiators, while the measured room is at least 0.1 °C above the level
  your mode keeps, no more than 0.5 °C under your target and at least 0.7 °C above the safety
  floor, it turns the heat down before a warm afternoon. This needs a complete hourly forecast for
  the next 12 hours and Weather Prediction on. It stops asking for the cut when the room loses that
  headroom; the pump's setting follows within the usual limits on changes, and recovery and
  safety guards still apply.
- Colder weather: when a colder day is coming, it heats ahead, earlier in a heavy house. Only at
  cheap times.
- Monthly peak: less heat close to this month's highest power use. Needs peak protection, and a
  power meter or the pump's current readings.
- Falling behind: when the pump can't keep up (NIBE's degree minutes drop) and the room is below
  the level your mode keeps (your target in Comfort, about 0.2 °C below in Balanced, about 1 °C
  below in Savings, never under the safety floor), more heat. A little at first, more if it gets
  worse. Where this starts depends on your location, the weather and your house.
- The pump's immersion heater: while the room is at or above that level, it keeps the pump from
  starting its immersion heater, which gives one kWh of heat for each kWh of electricity where the
  compressor gives more. Below that level the immersion heater may help. It learns where your pump
  starts it by watching its power (on nibe_heatpump, turn on "Int. el.add. Power", on an S-series
  "Power internal additional heat"); until it has seen that, it uses your model's factory setting.
- Comfort: it pulls the room back to your target.

Safety, the most expensive times, a new monthly peak and a room far too warm always win. One
exception: while the pump catches up after falling far behind, a price or power peak only limits
the extra heat to +0.5 to +1 °C.

When the room drifts below your tolerance, the cuts for price and peaks ease off. To avoid
flip-flopping, it holds back a reversal of 2 °C or more within 45 minutes. Safety comes first.
[Architecture](architecture/00_overview.md) has the full picture.

## Hot water

<img src="images/hot-water.png" alt="The spot price, the tank temperature and the hot-water boosts, from 03:00 to midnight" width="760"/>

Off by default. Turn on Hot Water Optimization and pick the boost switch in setup. Then EffektGuard
heats the tank when power is cheap and has hot water ready at your hot-water times. Each boost runs
at least 15 minutes, unless the house needs the heat or the tank or the pump can't be read. Turning
Hot Water Optimization off stops its boost. A boost you start yourself is left alone, and the pump
still heats a cold tank by itself.
[Hot water in detail](DHW_OPTIMIZATION.md).

## Safety

- Room below the safety floor (18 °C unless you lower it): it calls for full heat (+10). If the room
  is already warming up quickly (over 0.3 °C an hour), it eases to +7.5 so it doesn't overshoot. This
  needs a room sensor.
- Pump very far behind (past -1500 degree minutes): it never runs cooler than normal, unless the
  room is at or above the level your mode keeps. It adds no heat just to catch up: the compressor
  is already flat out, so the extra would come from the immersion heater.
- In both cases it stops its own hot-water boosts and starts none.
- It only sets whole degrees from -10 to +10, within your offset entity's range, and on its own at
  most once every 5 minutes.
- If it can't read the pump, it leaves the heating as it is and tries again. If that fails too, it
  stops its own hot-water boost, if it can still see the boost is on.
  `force_offset` can't override any of this.

## Services

| Service | Does | Limits |
|---|---|---|
| `effektguard.force_offset` | Holds the heat setting you choose | -10 to +10 °C for 0-480 min (0 = one cycle), once per 5 min |
| `effektguard.boost_heating` | Full heat (+10) | 30-360 min, once per 45 min |
| `effektguard.boost_dhw` | Hot-water boost | 30-180 min, once per 60 min, not during the [safety limits](#safety) or while the pump can't be read |
| `effektguard.reset_peak_tracking` | Clears the monthly peaks, for example at a new billing period | |
| `effektguard.reset_price_comparison` | Starts the monthly price-timing comparison again, for example after a wrong price or power reading | |
| `effektguard.calculate_optimal_schedule` | A 24-hour price preview | |

The first three need EffektGuard on, and act at once.

## Cost comparisons

The monthly price-timing comparison shows what the same metered energy would cost at each day's
average spot price, projected over 30 days. Positive means cheaper than that reference; negative
means dearer. It can be positive with EffektGuard off and does not measure energy saved or money
saved by EffektGuard. Its entity is `sensor.effektguard_monthly_price_timing_comparison`; an older
install keeps `sensor.effektguard_estimated_monthly_savings`, so its dashboards keep working.
Earlier recorded values used a different formula and are not verified savings either. The
projection uses every completed day observed so far, kept across restarts, so older months stay in
the average; missing readings and partial days limit how representative it is.
`effektguard.reset_price_comparison` clears it, today included; it then shows 0 until a day has
ended.

An observed OFF-period peak is a separate reference in the attributes, kept across restarts until
peaks from a new OFF period update it. Switching off for a while alone does not establish savings:
weather, room comfort, other loads, efficiency and stored heat also change. A savings measurement
needs a comparable baseline with those changes accounted for.
See the [measurement and verification guidance](https://www.energy.gov/cmei/femp/measurement-and-verification-activities-required-energy-savings-performance-contract).

## Dashboard charts

The README's chart on your own dashboard, plus the hot-water chart:
[dashboard-charts.yaml](dashboard-charts.yaml). It needs
[apexcharts-card](https://github.com/RomRider/apexcharts-card).

## Troubleshooting

| You see | Do this |
|---|---|
| Heating changes you didn't expect | Turn off the pump's own price control (see [What you need](#what-you-need-and-why)) |
| Repair: "No electricity price source" | Install GE-Spot, then pick its sensor: ⋮ → Reconfigure |
| Repair: "No hot-water control entity" | Pick the boost entity: ⋮ → Reconfigure. nibe_heatpump needs an `input_boolean` helper, or on an S-series `number.more_hot_water_40698` |
| EffektGuard entities unavailable | It can't read the pump (with MyUplink, the cloud may be slow or down). It leaves the heating as it is until it can |
| The heat setting doesn't move | Check that the thermostat is on Heat, and read the reasoning sensor. Changes under a whole degree are not sent |
| Peaks look wrong | Your power meter must go unavailable when it stops updating (MQTT `expire_after`, a template's `availability`) |
| Anything else | ⋮ → Download diagnostics, then open an [issue](https://github.com/enoch85/EffektGuard/issues) |
