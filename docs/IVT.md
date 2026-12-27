# IVT AirX 409

EffektGuard controls an IVT AirX 409 with a Bosch K 40 gateway through the custom integration
[Bosch/Buderus Home Comfort](https://github.com/SoftwareSchmied/ha-bosch-buderus-heating).

## Before the setup

1. Add that integration with cloud and local access. The cloud access changes the room setting, the
   local access reads the pump. It can take more than half an hour until all its sensors are there.
2. Turn on two of its sensors, which it adds turned off:
   - `SRC.SystemPowerSetp`, the output of the pump's controller. EffektGuard can't run without it.
   - The tank temperature TW1. Only hot water needs it.
3. Set the operating mode of the heating circuit to Manual. In any other mode the pump ignores the
   room setting. The setup checks this, and the log warns if the mode changes later.

## The base setting

This pump has no curve offset, so EffektGuard moves the room setting of its manual mode instead. The
base setting is the room setting that heats the house right without EffektGuard. It stands for
offset 0, and each step of offset is 0.9 °C more or less, rounded to half degrees: with a base of
20 °C, offset +2 sets 22 °C.

- A change in the pump's app or on its display does not last, because EffektGuard moves the setting
  again. To be warmer or cooler, change the target on the EffektGuard thermostat.
- Turned off or removed, EffektGuard sets the base setting again.
- Change the base under ⋮ → Reconfigure.

## The last setup step

- Leave the degree minutes empty. The pump does not show them, so EffektGuard computes them from
  the target supply temperature, the supply temperature and the controller's output.
- EffektGuard judges the heating curve by the target supply temperature too. The measured one swings
  between 25 and 40 °C as the compressor starts and stops.
- Without a room unit the pump gives no room temperature. Pick your own room sensors under
  "Additional indoor temperature sensors", or EffektGuard can't see that a room is too cold.

## What an IVT does not show

The setting "Minimum Hot Water at Scheduled Time" and the sensor Compressor Health Status: this pump
reports no minutes of hot water, and gives its compressor's speed in percent instead of Hz. If the
sensor was there before, Home Assistant keeps it as unavailable until you delete it.

## Not seen on a real pump yet

A defrost, and the electric heater starting while the pump heats the house. EffektGuard assumes that
the heater starts at -667 degree minutes, where the controller's output reaches 100 %. The figures
come from one pump on two days in December, at 4-5 °C outdoors, with two hot-water charges.
