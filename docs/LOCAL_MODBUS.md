# Local Modbus

With Home Assistant's generic [Modbus](https://www.home-assistant.io/integrations/modbus/)
integration, define sensors for the registers EffektGuard reads and wrap the offset register in a
template number so EffektGuard can write it.

- Needed: outdoor BT1 (40004), supply (40008 or 40071) and degree minutes (43005). Without them
  EffektGuard writes nothing.
- Optional: room BT50 (40033), tank BT7 (40013), compressor frequency (43136), the electric
  immersion heater's power (43084) and the phase currents BE1-BE3 (40083, 40081, 40079).
- Scale: temperatures, degree minutes, compressor frequency and the phase currents are raw x10, so
  use `scale: 0.1`. The immersion heater's power is raw x100, so use `scale: 0.01`. The offset
  register is not scaled.
- Names: put the register number in each entity id, for example `sensor.bt1_outdoor_40004`, and
  give temperatures `unit_of_measurement: °C`. Then EffektGuard finds them by itself. Or pick them
  by hand in the last setup step.

These are the F-series registers. For an S-series, see [below](#s-series).

The offset register, 47011, as a template number:

```yaml
template:
  - number:
      - name: "Heat Offset S1 47011"
        unique_id: nibe_heat_offset_s1_47011
        state: "{{ states('sensor.heat_offset_s1_47011') | float(0) }}"
        availability: "{{ has_value('sensor.heat_offset_s1_47011') }}"
        min: -10
        max: 10
        step: 1
        set_value:
          - action: modbus.write_register
            data:
              hub: nibe
              slave: 1
              address: 47011
              value: "{{ (value | int) % 65536 }}"
```

`min` and `max` are required: a template number defaults to 0-100, and EffektGuard clamps to the
entity's range, so without them a negative offset would never reach the pump. The displayed value
catches up on the sensor's next poll (`scan_interval`, 15 s by default). Select this number as the
offset entity in the first setup step.

## S-series

An S-series has Modbus TCP built in (menu 7.5.9) and numbers its registers differently. The
`address` in YAML is the pump's own number, as in its register export and in NIBE's "Modbus
S-series" (M12676). nibe_heatpump's entity ids carry that number plus 40001 for a holding register
and plus 30001 for an input register.

| | Pump's number | In nibe_heatpump |
|---|---|---|
| Offset | holding 30 | 40031 |
| Degree minutes | holding 11, 32-bit with the low word first | 40012 |
| Outdoor BT1 | input 1 | 30002 |
| Supply BT2 | input 5 | 30006 |
| The immersion heater's power | input 1027 | 31028 |
| More hot water (the [hot-water boost](DHW_SETUP.md)) | holding 697 | 40698 |

- Pick the entities by hand in the last setup step: an S-series' 40033 is not the room temperature.
  The immersion heater's power can't be picked by hand: put 31028 in its entity id.
- A VVM S320 or S325 has no offset entity in nibe_heatpump up to nibe 2.26.0. Define register 30
  as the template number above, next to nibe_heatpump.
- "External adjustment climate system 1" (40052) is not the offset. The pump follows it only while
  its external adjustment is active: over Modbus, 2 in register 2740 and 1 in 2741, from pump
  software 2.4.3.
