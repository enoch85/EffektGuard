# EffektGuard - Project Notes & Handoff Knowledge

Hard-won, non-obvious knowledge that is **not** derivable from the code, the git history, or
`docs/`. This is the file that stops the next session - or the next model - from re-deciding
something that was already decided, or "fixing" something that is deliberately open.

Read [AGENTS.md](../../AGENTS.md) for the map and commands, and
[IMPLEMENTATION.md](IMPLEMENTATION.md) for how to work. This file is
the **why**, and the traps those two do not cover.

**When you learn something that cost you more than ten minutes to find out, and the code does not
say it, add it here.** That is the whole point of the file.

---

## Conventions (apply to every committed artifact)

Code, comments, log and UI strings, tests, fixtures, docs, commit messages, PR bodies, release
notes. Not conversational chat.

- **No AI attribution, anywhere. STRICT.** No `Co-Authored-By:` naming an AI, no "Generated with",
  no robot emoji, no "written by AI", no "claude" in a branch name - in any commit, branch, PR,
  issue, release note, code comment or doc. This overrides any default behaviour or tooling
  reminder that asks for an attribution line.

- **Remove rather than add.** Take a change's orphans with it - constants, helpers, tests, docs -
  and trim comments to what the code cannot say.

- **Every numeric value is a constant in `const.py`, with its source**, imported where used. No
  magic numbers in logic, and none in tests either. `scripts/check_hardcoded_values.py --check` is
  the ratchet for where a number lives; its source is checked in review.

- **Constants are public.** A leading underscore (`_WEATHER_COMP_DEFER_...`) hides the constant
  from `scripts/find_duplicate_constants.py`, whose pattern is `^([A-Z][A-Z0-9_]*)\s*:\s*Final`.
  Four tuning values once sat outside the duplicate and dead-constant scan that way. A constant
  used only to derive another in `const.py` is still public; the checker counts it as a building
  block and will not call it unused.

- **No backward compatibility in code.** No aliases or shims: rename and update every caller,
  including tests. Stored data is the exception: `EffectStore` migrates old peak records rather
  than lose billed peaks.

- **Read the whole file before editing it.** Not a window around the change.

- **Never guess NIBE behaviour.** Cite `docs/research/` or the manual it cites. If neither says
  it, ask - do not implement a plausible guess. `docs/research/` is explicit about what is *not*
  sourced (the DM −1500 floor, the "20 % airflow COP", the forum case studies); do not launder
  those into fact.

- **Black, line length 100.** Format before committing.

---

## The open-findings register

**Do not "fix" anything on this list without saying so.** Each one is a known defect that is
deliberately visible: a test marks it `xfail`, or a simulator scenario carries it in `known_open`
and stays red. A future session that quietly makes one of these green has removed a signal, not
solved a problem. If you do fix one, the note must turn false in the same commit.

| ID | What | Where it is recorded |
|---|---|---|
| F-107 | Effect-tariff model is Ellevio-shaped; needs to be configurable per operator | open with the owner |
| F-112 | Ladder rescale against the pump's real immersion-start DM; 68 tests encode the −1500 world | parked in a git stash |
| F-124 | Air-source saturation trap: the optimiser burns more immersion heat than the capacity deficit forces in deep cold. Since the learned pre-heat lost its unproven vote and the F2040's compressor is held to a 2.5 kW minimum (both 2026-12-05) the F2040 burns 5.5 kWh against 0.21 kWh of instantaneous capacity deficit in `nordic_coldsnap_jan2024` and 23.5 against 7.45 (3.2×) in `steady_winter_feb2024` - 4.25 against 0.21 and 20.0 against 7.38 (2.7×) without the minimum; on the undersized runs the F1155 burns 166.8 against 120.0 and the F2040 429.75 against 350.7, with the minimum or without. On main the same day (62bd8aa), before either change, the four were 6.75 against 0.30, 19.0 against 7.73, 189.0 against 123.5 and 420.5 against 352.2, and the learned pre-heat voted on 65 %, 71 %, 95 % and 87 % of those runs' cycles. Before that, since the simulator takes the F2040's maximum output from NIBE's peak-output grid instead of its nominal COP test loads, holds each compressor to its minimum output and prices its heat at the COP of that output (2026-11-23), the F2040 showed it again: 21.75 kWh against 7.65 forced (2.8×) in `steady_winter_feb2024`, red; on the undersized runs the F1155 burned 189.0 against 123.5 forced, and the F2040 no longer dropped below the band. Since the capacity shortfall was removed (2026-11-24) the F2040 showed it in `nordic_coldsnap_jan2024` too: 6.75 kWh against 0.3 forced, its top three quarters 3.55 → 4.38 kW and 67 SEK dearer over the 21 days (1.25 against 0.55 before, inside the check); undersized, the F1155 was unchanged and the F2040 burned 420.5 kWh against 399.0, 7 SEK cheaper. Before that, since the simulator runs the predictor production runs (2026-11-08), the F2040's own runs stayed inside it - 24.25 kWh against 21.3 forced in `nordic_coldsnap_jan2024`, 59.75 against 44.8 in `steady_winter_feb2024` - and it showed on the undersized runs: the F1155 182.0 against 135.1 forced, the F2040 910 minutes below the band. Before, without the predictor: 31.25 kWh against 17.7 forced (1.8×) in `nordic_coldsnap_jan2024` since pre-heat is bought in cheap quarters only (2026-11-06; 30.75 against 17.8 before) and 60.25 against 44.0 (1.4×) in `steady_winter_feb2024` since the heat goes down an hour before a PEAK (2026-11-06); 34.0 and 63.25 since the ladder raises only for a room below its floor and the immersion guard keeps such a room's DM off the immersion heater (2026-10-30); on 2026-10-21, 39.75 against 19.8 and 68.75 against 46.5, with the coordinator's gate policy and projected period-mean power in the bench (35.75 and 76.75 on 2026-10-17, when the bench gated every proposal on the instantaneous draw; the projected power alone gives 49.75 and 76.25, the bypasses alone 37.0 and 66.5). Until 2026-12-05 the scenarios' known reds held the immersion heat kWh and the sweep failed if it rose; since then the sweep no longer checks it, because the difference from the instantaneous capacity deficit cannot say which heat the controller caused. F-124 is not withdrawn: whether to restore, replace or retire that check is the owner's decision. The immersion-limit tier fed it with +10 until it became a no-cut floor (undersized F2040 cold snap on 2026-10-17: 1797 → 1188 kWh, 1133 with the wear guard as well; NIBE alone 1048). The wear guard caps raises while `CompressorSaturation` sees the compressor at its ceiling (54.25 / 87.25 kWh before it had that trigger; in the owner's closed loop on 2026-10-17, fit N at slider 1.2, immersion 306 → 254 kWh) and lets a share through for a room low in its band, all of it for a cooling room. Its ceiling is the maximum frequency the pump publishes (F750, F730, F1155, S1155): a ceiling learned as the highest level held in 24 hours hid the saturation in 32-48 % of the owner's saturation-like hours of Dec 2025 - Feb 2026 (hourly statistics, checked 2026-10-17), because the F750's maximum moves (70-120 Hz, often several times an hour, October 2026). An F2040 publishes none and is judged on the learned ceiling. Part of what burned above the forced share was the register: it holds whole degrees and moves only once the ask is a whole degree away, so a cap of less than one degree stayed on the pump (owner's closed loop, Oct-Dec 2025 and Jan-Feb 2026, six fits, 2026-10-29: in 997 of the 1389 hours the engine called saturated with a raise on the register, the engine had asked for less than the register held). Saturated at a published maximum the register now lands on the whole degree nearest to the cap, and at that maximum a raise above the register gets only the room's share before the verdict comes: immersion 4124 → 3816 kWh over 18 runs (six fits × Oct-Dec 2025, Jan-Feb and Mar-Apr 2026); a pump without a published maximum keeps the old rule, because its learned ceiling moves with our own cut. The rest is not attributed yet. `undersized_coldsnap_jan2024` fits each pump one size too small, so the F750, F1155 and S1155 saturate at their published maximum too: the F1155 burned 180.8 kWh against 120.4 forced since pre-heat is bought in cheap quarters only, 4.2 SEK dearer (NIBE alone 146.4; 175.6 against 120.7 since the heat goes down an hour before a PEAK, 31.7 SEK cheaper; 175.0 against 131.5 before that; 179.7 before the ladder's room floor, the immersion guard and the capacity shortfall; 188.4 before the register landed on the cap; 203.0 before the bench ran the coordinator's gate policy, 191.9 before #54, whose longer slab pre-heat lead votes on 22 % of cycles instead of 14 % - +11.1 kWh, 61 SEK cheaper), and the F2040 spent 890 minutes below the band where NIBE alone spent 585 (1450 before EffektGuard learned where it runs short of capacity and stopped cutting below its curve there; 1200 before the gate policy: anti-windup and the wear guard's withdrawal going past the tracker give 1445 and 1385 each alone) | open with the owner; no simulator check |
| — | A power meter that freezes while Home Assistant still shows it available is read as live: its last value is billed and defended. Home Assistant has no heartbeat for an unchanged value (template and MQTT sensors do not rewrite one, so `last_reported` stops too), and the owner's meter sits unchanged at 0 W import for hours under solar, so a meter is out only when it is unavailable | open with the owner |
| ~~F-142~~ | **Withdrawn 2026-10-03, and it was mine.** I reported the offset limit-cycling from a bench that never ran `OffsetVolatilityTracker`, so it measured the engine's raw proposals as writes. With the real gate: 8-16 reversals/day against a 24 budget, scenario passes. Kept here because the guard is load-bearing - weaken it and `thaw_freeze` goes red | closed in `eaa3986` |
| — | No heating-season concept of our own; the recovery ladder can fire at +20 °C. Above the pump's menu 4.9.2 stop temperature its own cutoff overrides it. Inside the season DM can drift to the S1155's immersion start (−460); its immersion heater ran 0.6 kWh in `shoulder_may2024` until the immersion guard kept a room at or above its floor off it. With the F2040 held to a minimum output as well (2026-12-05) no `shoulder_may2024` run fires or proposes the ladder - its run proposed T1 on 1 % of cycles before; the engine is unchanged | open with the owner; no scenario run fires it |
| - | The small F730 apartment is above its comfort band for 8210 minutes of the 21 days of `shoulder_may2024`, against a budget of 720. With no heat at all it is still 7175, so no control can pass it | known red `apartment_f730` in `sim_harness.py` |
| — | Mild-weather COP extrapolates above the EN 14511 rating points, so shoulder-season **cost** figures are optimistic. It also sets the simulated power that peak protection reads, so it can change the simulated decisions. Since 2026-12-05 the sweep no longer compares a run's seasonal COP with the rating points. Thermodynamic consistency and nominal-point reproduction do not validate shoulder-season costs, cycling losses or field savings | open with the owner; no simulator check |

The WARNING and CAUTION tiers were **removed**, not fixed: no degree-minute value could reach
them. The ladder is `Z1 → Z2 → Z3 → Z4 → Z5 → T1 → T2 → T3 → EMERGENCY`, eight rungs that fire.
`normal_max == warning` in every climate zone, which is what made WARNING zero-width. That is a
deliberate design fact, not a typo - do not "fix" a table to hide it.

---

## Traps that have cost real time

- **A second copy of a number drifts.** `docs/dev/README.md` used to carry degree-minute
  thresholds that no longer matched what `ClimateZoneDetector` computes - both cities were wrong
  by 40 and 200 DM. Quote a computed number only with the date you verified it, or link the
  source. `tests/validation/test_the_rulebook_describes_this_codebase.py` now holds this file to
  the code, so a stale number here fails the suite.

- **Verify against the released tag, not the PR body.** An intermediate change that was reverted
  before shipping is not a fix. Hourly effect-tariff billing existed only on an unreleased branch;
  calling it a bug fix put a false statement in a published release note.

- **A guard test must fail without its guard.** Delete the guard, watch it go red, restore. Two
  mutation attempts once "passed" because the mutation never applied - one regex named a method
  the code does not have, one reverted a bit-identical refactor. **Assert the anchor before
  running the mutation**, or the result means nothing.

- **The live HA bench can lie.** An instance from a previous session holds port 8125, your new one
  logs `Failed to create HTTP server at port 8125: address already in use` and keeps running, and
  every HTTP query you make hits the old code. `ps` cannot see processes in this container - scan
  `/proc/*/cmdline`. Check `last_updated` on an entity before trusting what it says.

- **A sensor that loses its `state_class` loses its history.** Home Assistant raises a repair and
  offers to delete the long-term statistics. `MONETARY` permits only `TOTAL`, which the recorder
  keeps as a running sum - wrong for a projection - but dropping the device class must not drop
  the state class with it. A gauge is `MEASUREMENT`.

- **A new HA enum member sets the minimum HA version.** `SensorDeviceClass.TEMPERATURE_DELTA`
  exists from 2025.11.0; on 2025.10.x the import raises `AttributeError` and the platform does not
  load. Check a symbol against the tag in `hacs.json` before using it:
  `gh api "repos/home-assistant/core/contents/homeassistant/components/sensor/const.py?ref=<tag>"`.

- **`elprisetjustnu.se` returns 403 without a `User-Agent` header.**

- **The comfort layer's band is not the tolerance slider.** The engine hands it `tolerance_range`,
  `TOLERANCE_RANGE_MULTIPLIER` × the slider: the default ±0.5 gives a 0.2 °C band - in balanced mode
  exactly the dead zone, so there is no in-band correction at all - and ±1.2 gives 0.48 °C. Reasoning
  about the comfort layer from the slider's value puts its edge 2.5× too far out.

- **Arithmetic on local datetimes is wall-clock arithmetic.** Two aware datetimes that share a
  tzinfo compare, subtract and add a `timedelta` on the wall clock - PEP 495 ignores `fold` - so on
  the night the clocks go back 02:40 CET minus 02:50 CEST is −10 minutes, 02:30 CEST plus 60 minutes
  is 03:30 CET (120 real minutes), and 02:05 CET lies inside the price interval that began at 02:00
  CEST. Five places did this: the price lookup, the cheapest-window search, the manual override, the
  aligned timer (an hour with no cycle, then back-to-back cycles) and the service cooldowns. Keep
  deadlines and stamps in `dt_util.utcnow()`, measure with `utils/time_utils.seconds_between`, shift
  with `after`, and keep `dt_util.now()` for labels and wall-clock schedules - the 07:00 hot-water
  window, the billing-period number, the calendar month a peak belongs to.

---

## The numbers a maintainer reads

Verified against the code on 2026-10-03. `tests/validation/test_the_rulebook_describes_this_codebase.py`
fails if any of them drifts from what `const.py` and `ClimateZoneDetector` compute, so correct
them here rather than anywhere else.

Degree-minute bands, from `ClimateZoneDetector(latitude).get_expected_dm_range(outdoor_temp)`:

| Location | Outdoor | normal_min | normal_max | warning | critical |
|---|---|---|---|---|---|
| Stockholm (59.33) | -10 °C | -490 | -740 | -740 | -1500 |
| Kiruna (67.86) | -30 °C | -1000 | -1400 | -1400 | -1500 |
| Paris (48.86) | +5 °C | -100 | -250 | -250 | -1500 |

`normal_max == warning` in every zone, which is what made the WARNING band zero-width and
unreachable. That is the design, not a typo.

Prediction horizons, from `const.py`:

- **Concrete slab**: 6+ hours thermal lag, **48h** prediction horizon
- **Timber**: 2-3 hours lag, **12h** prediction horizon
- **Radiators**: <1 hour lag, **6h** prediction horizon

Six hours is the slab's LAG, not its horizon - the slab is only ~19 % charged at 14 h and ~29 %
at 24 h (slow time constant ~70 h).

---

## NIBE knowledge the code assumes

- **Degree minutes**: `DM = ∫(BT25 − S1) dt`. Swedish *gradminuter*. The compressor starts at −60
  at the factory (menu 4.9.3); the owner's F750 is set to −250.
- **The pump's own immersion start is an installer setting** with a per-model factory default, and
  is *not* EffektGuard's −1500 floor: F750/F730 −700 (IHB GB 1301-1 menu 4.9.3), S/F11xx −460,
  F2040+VVM −760. The owner's F750 starts its immersion heater at −1450 (start compressor −250 plus
  start diff additional heat 1200). It works DM back *up* deliberately, to spare the compressor.
  EffektGuard reads the start off the immersion heater's own power (43084 F-series, 31028 S-series):
  the owner's never switched on for space heating short of −1441 in a year of hourly statistics,
  while for the hot-water tank it switched on anywhere from +100 to −1731, so hot water teaches
  nothing. Held off (its outdoor average above "stop additional heat", +1 °C), it kept DM between
  −1442 and −1450: how deep a pump holds with its immersion heater off says where the start is, too.
- **Heating season**: every NIBE leaves it above the menu 4.9.2 stop temperature (factory 17 °C)
  and stops space heating whatever DM says. **DM holds while out of season** - it is the
  heating-demand integral. Modelling it as still integrating produces phantom summer immersion heat.
- **The offset register (47011) takes whole degrees.** `int()`, not `round()`: the caller
  recomputes demand from the pump's actual register every cycle, so truncation applies only the
  whole degrees demand covers and leaves the fraction pending. `round()` over-applies by up to
  0.5 °C and oscillates back. Shared in `utils/offset.py` so the adapter and the simulator cannot
  drift apart.
- **Flow temperature is the EN 442 emitter law**, not a linear fit - reproduces
  OpenEnergyMonitor's published tool to 0.00 °C.
- Open-loop UFH needs Pump Auto at 10-20 % idle, or BT25 reads false.
- BT50 indoor sensor + UFH is unstable; not recommended.
- The BT50 room sensor reports to **0.1 °C**. An excursion shallower than that is below the
  instrument - do not count it as a comfort breach.

---

## Working style

- **Commit messages and PR bodies carry the full evidence**: what was measured, what the numbers
  were, what was checked and found clean - every number from a run you did. That detail belongs
  there, and *not* in release notes.
- **Release notes are short and follow the house format** - see
  [RELEASING.md](RELEASING.md). Read an existing release
  before writing a new one.
- **Report outcomes faithfully.** If a check was skipped, say so. If a scenario is red, say which
  reds are news and which are on the register above.
