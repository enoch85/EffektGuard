"""The heat-pump models must come from the datasheets, not from an invented curve.

Every profile in `models/nibe/` once carried an outdoor-keyed `cop_curve` whose docstring called it
"Real-world COP curve (tested and validated)" and sourced it to "NIBE F750 datasheet, Swedish NIBE
forum validation". It was neither: the F750 and F730 shipped BYTE-IDENTICAL curves despite different
published outputs, and the F750's said COP 5.0 at +7 C outdoor - a figure in no NIBE document, at a
condition an EXHAUST-AIR pump is never rated at (its points are A20(12), 20 C extract air; outdoor
air never touches its evaporator).

What the datasheets say, and what this file checks the model against:

    NIBE F750, "Output data according to EN 14 511", part no. 066 063:
        4.994 kW / COP 2.43   A20(12)W45, 252 m3/h, MAX compressor frequency
    F2040 (air source): nominal COP test loads are separate from peak capacity. The output sheet
        gives 9.2 kW at A7/W35, compared with its nominal COP test load of 3.86 kW.

The old curve gave the F750 an 8 kW compressor (it makes 4.994),
and dropped a ground-source F1155's COP because the outdoor AIR got cold - though its heat source is
0 C borehole brine. Each profile now carries its EN 14511 rating points VERBATIM, and the
simulator's COP is

    COP = eta_exergy(load, flow) x Carnot(source, flow)

with eta fitted to each machine's own published points - a claim that CAN be falsified, which the
curve it replaced could not be, and this file falsifies it or fails.
"""

from __future__ import annotations

import importlib.util
import pathlib
from dataclasses import fields, replace

import pytest

from custom_components.effektguard.models.nibe import (
    NibeF730Profile,
    NibeF750Profile,
    NibeF1155Profile,
    NibeF1255Profile,
    NibeF2040Profile,
    NibeS1155Profile,
)
from custom_components.effektguard.models.registry import HeatPumpModelRegistry

_SPEC = importlib.util.spec_from_file_location(
    "sim_harness", pathlib.Path("scripts/simulation/sim_harness.py")
)
sim = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sim)

# The profiles the simulator runs, one house each. Every registered profile - these and the ones
# not simulated - must still carry its sourced datasheet: see `registered_profile`.
PROFILES = [
    NibeF750Profile,
    NibeF730Profile,
    NibeF1155Profile,
    NibeS1155Profile,
    NibeF2040Profile,
]

# The model must reproduce every point it was fitted on to within this. Measured: 0.82 % worst.
DATASHEET_TOLERANCE_PCT = 2.0

# Leave one W45 condition out at a time. Four training points identify the three parameters
# without importing the fallback flow prior. Measured 2026-11-08: 1.25 % worst error.
HELD_OUT_TOLERANCE_PCT = 8.0


@pytest.fixture(params=PROFILES, ids=lambda p: p().model_name)
def profile(request):
    return request.param()


@pytest.fixture(params=sorted(HeatPumpModelRegistry.get_supported_models()))
def registered_profile(request):
    return HeatPumpModelRegistry.get_model(request.param)


def _house_for(profile):
    """A HouseConfig wrapping this profile, so the real simulator physics is exercised."""
    return next(h for h in sim.HOUSES if h.profile.model_name == profile.model_name)


class TestEveryNumberHasASource:
    """No source, no number. That is the whole rule, and it was not being followed."""

    def test_the_profile_carries_its_datasheet(self, registered_profile):
        profile = registered_profile
        assert profile.datasheet_points, (
            f"{profile.model_name} has no EN 14511 rating points. Every performance figure in this "
            f"package is now derived from the manufacturer's published measurements, because the "
            f"ones that were not turned out to be a template with the digits nudged."
        )
        assert profile.datasheet_source, (
            f"{profile.model_name} does not say where its numbers came from. The last time this "
            f"field said 'NIBE F750 datasheet, Swedish NIBE forum validation', the numbers were in "
            f"neither."
        )

    def test_every_rating_point_names_its_condition(self, registered_profile):
        """`A20(12)W35, 252 m3/h, min compressor frequency` is the datasheet's own string.

        Without it a rating point is just four floats, and four floats are what got invented.
        """
        profile = registered_profile
        for point in profile.datasheet_points:
            assert len(point.condition) > 8 and any(
                c.isdigit() for c in point.condition
            ), f"{profile.model_name} has a rating point with no condition: {point.condition!r}"

    def test_the_two_exhaust_air_pumps_no_longer_share_one_curve(self):
        """The tell. Different machines, byte-identical COP curves, for a year."""
        f750, f730 = NibeF750Profile(), NibeF730Profile()

        assert f750.datasheet_points != f730.datasheet_points, (
            "The F750 and F730 carry identical performance data. They are different machines: "
            "NIBE publishes 4.994 kW / COP 2.43 for one and 5.35 kW / COP 2.43 for the other."
        )

    @pytest.mark.parametrize(
        ("pump", "drawn"),
        [
            # "Supplied power (PE)", F1155-12: 1.04, 1.27, 1.03 and 1.30 kW (IHB EN 331342-6 p.73)
            (NibeF1155Profile(), (1.03, 1.30)),
            # NIBE prints no power for it: 1.27 kW of heat at COP 4.79, and 5.35 kW at COP 2.43
            (NibeF730Profile(), (0.27, 2.20)),
            # Worked out, not typed beside them: with the two points at 0 C brine only
            (
                replace(
                    NibeF1155Profile(), datasheet_points=NibeF1155Profile().datasheet_points[:2]
                ),
                (1.04, 1.27),
            ),
        ],
    )
    def test_the_power_shown_is_that_of_the_rating_points(self, pump, drawn):
        assert pump.typical_electrical_range_kw == drawn

    def test_the_f1155_is_not_set_slightly_below_the_s1155(self):
        """Its docstring said it was. The datasheets say they are the same machine."""
        assert NibeF1155Profile().datasheet_points == NibeS1155Profile().datasheet_points, (
            "The F1155 and S1155 publish IDENTICAL EN 14511 data at every size. The old profile "
            "'set' the F1155's COP curve slightly below the S1155's - which was not merely "
            "unsourced, it was wrong."
        )

    def test_the_f1255_heats_as_the_f1155_it_is(self):
        """The F1255 is an F1155 with a water heater built in. Its manual prints the same numbers."""
        f1255, f1155 = NibeF1255Profile(), NibeF1155Profile()
        differ = {f.name for f in fields(f1255) if getattr(f1255, f.name) != getattr(f1155, f.name)}

        assert differ == {"model_name", "datasheet_source"}, (
            f"The F1255 departs from the F1155 in {sorted(differ)}. Its manual prints the F1155's "
            f"values; a departure needs the F1255 manual page that says so."
        )


class TestTheModelReproducesTheDatasheet:
    """The claim that can be falsified. It is the difference between a model and a decoration."""

    def test_it_reproduces_every_point_it_was_fitted_on(self, profile):
        house = _house_for(profile)
        rated_airflow = max(
            (p.airflow_m3h for p in profile.datasheet_points if p.airflow_m3h), default=None
        )

        for point in profile.datasheet_points:
            if rated_airflow is not None and point.airflow_m3h != rated_airflow:
                continue  # a different source condition - see exergy_fit

            load = point.heat_output_kw / profile.max_heat_output_kw
            eta = house.exergy_efficiency(load, point.flow_temp_c)
            modelled = eta * house.carnot_at(point.source_temp_c, point.flow_temp_c)
            error = abs(modelled - point.cop) / point.cop * 100

            assert error < DATASHEET_TOLERANCE_PCT, (
                f"{profile.model_name} at '{point.condition}': NIBE measured COP {point.cop:.2f}, "
                f"the model says {modelled:.2f} ({error:.1f}% out). The model exists to reproduce "
                f"this machine's own published measurements; if it cannot, it is not a model of "
                f"this machine."
            )

    def test_it_predicts_the_points_it_never_saw(self, monkeypatch):
        """Leave one rating condition out, with neither its label nor the fallback prior in the fit.

        Holding both W45 rows out left only three W35 rows, which cannot identify a flow slope.
        That exercised an assumed fixed prior. Each fold here instead trains on four points,
        including the other W45 condition. It validates interpolation across these nominal
        conditions, not extrapolation to unseen flow temperatures or the full operating envelope.
        """
        profile = NibeF2040Profile()
        house = _house_for(profile)
        held_indices = [i for i, p in enumerate(profile.datasheet_points) if p.flow_temp_c == 45.0]
        assert len(held_indices) == 2

        def fit_without(candidate, held_index):
            seen = tuple(p for i, p in enumerate(candidate.datasheet_points) if i != held_index)
            return replace(house, profile=replace(candidate, datasheet_points=seen))

        for index in held_indices:
            point = profile.datasheet_points[index]
            fitted = fit_without(profile, index)
            assert len(fitted.profile.datasheet_points) == 4
            assert all(p.condition != point.condition for p in fitted.profile.datasheet_points)
            coefficients = fitted.exergy_fit
            # Changing the held-out label must not affect the training fit.
            poisoned = replace(
                profile,
                datasheet_points=tuple(
                    replace(p, cop=p.cop * 2.0) if i == index else p
                    for i, p in enumerate(profile.datasheet_points)
                ),
            )
            assert fit_without(poisoned, index).exergy_fit == pytest.approx(coefficients)
            # Four training points must identify flow response without the assumed prior.
            monkeypatch.setattr(sim, "FLOW_EXERGY_PENALTY_PER_K", 1.0)
            assert fit_without(profile, index).exergy_fit == pytest.approx(coefficients)

            load = point.heat_output_kw / fitted.profile.max_heat_output_kw
            modelled = fitted.exergy_efficiency(load, point.flow_temp_c) * fitted.carnot_at(
                point.source_temp_c, point.flow_temp_c
            )
            error = abs(modelled - point.cop) / point.cop * 100
            assert error < HELD_OUT_TOLERANCE_PCT, (
                f"F2040 at '{point.condition}': measured COP {point.cop:.2f}, predicted "
                f"{modelled:.2f} ({error:.1f}% out) using only the other rating conditions"
            )


class TestThePhysicsIsTheRightWayUp:
    """A sign error here is invisible to the Carnot guard, so it is pinned directly."""

    def test_efficiency_falls_as_the_compressor_is_pushed(self, profile):
        """An inverter gets LESS efficient the harder it runs.

        A fit with efficiency RISING with load extrapolates to COP 9.86 at full load and 35 C flow,
        under Carnot's ceiling of 12.5 there - so the second-law guard cannot catch it. (The trap:
        the F750's two minimum-frequency points differ by AIRFLOW, 108 vs 252 m3/h, not by load;
        treating them as a load pair turns the physics upside down.)
        """
        _, load_slope, _ = _house_for(profile).exergy_fit

        assert load_slope < 0, (
            f"{profile.model_name}'s exergy efficiency RISES with compressor load "
            f"(slope {load_slope:+.3f}). A heat pump does not get more efficient by working "
            f"harder. This is the sign error that produced COP 9.86, and the Carnot guard cannot "
            f"catch it."
        )

    def test_hotter_water_costs_efficiency_beyond_carnot(self, profile):
        """A real machine loses MORE than Carnot predicts when you raise the flow temperature."""
        _, _, flow_slope = _house_for(profile).exergy_fit

        assert flow_slope < 0, (
            f"{profile.model_name}'s exergy efficiency RISES with flow temperature "
            f"(slope {flow_slope:+.4f}). Running hotter water is not free, and running COOLER "
            f"water is the entire mechanism by which weather compensation saves money."
        )

    def test_no_machine_beats_carnot_anywhere_the_simulator_goes(self, profile):
        house = _house_for(profile)

        for outdoor in (-20.0, -10.0, 0.0, 10.0):
            for flow in (25.0, 35.0, 45.0, 55.0):
                for load in (0.1, 0.5, 1.0):
                    cop = house.cop_at(outdoor, flow, load)
                    ceiling = house.carnot_cop(outdoor, flow)
                    assert cop <= ceiling, (
                        f"{profile.model_name} at {outdoor:+.0f} C, {flow:.0f} C flow, "
                        f"{load:.0%} load: COP {cop:.2f} beats the Carnot limit {ceiling:.2f}."
                    )


class TestTheHeatSourceIsNotTheWeather:
    """Four of these five machines do not know what the weather is doing, and now nor does the model."""

    @pytest.mark.parametrize("model", ["F750", "F730", "F1155", "S1155"])
    def test_a_pump_that_does_not_breathe_outdoor_air_has_a_flat_cop(self, model):
        """The one that mattered most. An F1155's COP fell from 5.3 to 3.3 because of the WEATHER.

        Its heat source is brine from a borehole. NIBE's capacity chart plots its output against
        "Incoming brine temp, C" and there is no air-temperature rating point in its datasheet at
        all. An exhaust-air pump breathes 20 C house air. Neither cares about the sky.
        """
        house = next(h for h in sim.HOUSES if h.profile.model_name == model)

        warm = house.cop_at(7.0, 40.0, 0.6)
        freezing = house.cop_at(-20.0, 40.0, 0.6)

        assert warm == pytest.approx(freezing), (
            f"{model}'s COP moves from {warm:.2f} to {freezing:.2f} when the outdoor air goes from "
            f"+7 C to -20 C, at the same flow temperature and the same load. Its heat source did "
            f"not move. The old curve did exactly this, and the simulator priced a month of "
            f"electricity with it."
        )

    def test_the_air_source_pump_is_the_only_one_that_does_care(self):
        """And for the F2040 it is real, measured, and in the datasheet: COP 4.65 -> 2.68."""
        house = next(h for h in sim.HOUSES if h.profile.model_name == "F2040")

        assert house.cop_at(7.0, 35.0, 0.6) > house.cop_at(-7.0, 35.0, 0.6) * 1.2, (
            "The F2040's source IS the outdoor air. Its COP must fall with the weather - NIBE "
            "publishes 4.65 at 7/35 and 2.68 at -7/35 - and it is the ONLY machine here for which "
            "an outdoor-keyed curve was ever meaningful."
        )


class TestCapacityComesFromTheDatasheetToo:
    """The 8 kW compressor that does not exist."""

    def test_no_machine_can_make_more_than_it_is_published_to_make(self, profile):
        house = _house_for(profile)

        for outdoor in (-20.0, -10.0, 0.0, 7.0, 15.0):
            capacity = house.capacity_kw_at(outdoor)
            assert capacity <= profile.max_heat_output_kw + 1e-9, (
                f"{profile.model_name} is modelled as making {capacity:.2f} kW at {outdoor:+.0f} C, "
                f"above its published maximum of {profile.max_heat_output_kw:.2f} kW. The F750 was "
                f"given 8.0 kW against a published 4.994, and it is the reason no exhaust-air pump "
                f"has ever saturated in this simulator."
            )

    def test_the_exhaust_air_pumps_are_bounded_by_the_air_they_breathe(self):
        """~5 kW, and it does not depend on the weather. It depends on the ventilation rate."""
        for model, published in (("F750", 4.994), ("F730", 5.35)):
            house = next(h for h in sim.HOUSES if h.profile.model_name == model)

            assert house.capacity_kw_at(-20.0) == pytest.approx(published), (
                f"{model} must make {published} kW whatever the weather - its evaporator is fed by "
                f"the house's own ventilation air at 20 C, and its output is set by the airflow."
            )

    def test_nominal_cop_loads_do_not_limit_maximum_capacity(self):
        house = next(h for h in sim.HOUSES if h.profile.model_name == "F2040")
        for point in house.profile.datasheet_points:
            assert (
                house.capacity_kw_at(point.source_temp_c, point.flow_temp_c) > point.heat_output_kw
            )


class TestTheImmersionHeaterIsAlsoFromTheDatasheet:
    """It was ONE invented number, applied to five machines, matching none of them.

    The simulator gave every house the same `IMMERSION_STEP_KW = 3.0`. NIBE ships the F750 and F730
    with a 6.5 kW immersion heater set to 3.5 kW at delivery, the F1155-12 and S1155-12 with a 7 kW
    immersion heater in seven automatic steps, and the F2040 with NO IMMERSION HEATER AT ALL - it is
    an outdoor monobloc, and the electric addition belongs to the indoor module it is paired with.
    """

    def test_each_machine_carries_its_own_published_immersion_heater(self, registered_profile):
        profile = registered_profile
        published = {
            "F750": 3.5,  # "6.5 (3.5) kW" - max 6.5, delivery setting 3.5
            "F730": 3.5,
            "F1155": 7.0,  # additional power 1/2/3/4/5/6/7 kW
            "F1255": 7.0,
            "S1155": 7.0,
            "F2040": 0.0,  # it has none
            "S735": 9.0,  # "9.0 (9.0) kW" stainless and enamel; copper and 1x230 V "6.5 (6.5)"
            "AirX 409": 9.0,  # 3/6/9 kW, in its indoor unit AirModule E
        }

        assert profile.immersion_heater_kw == published[profile.model_name], (
            f"{profile.model_name}'s immersion heater is "
            f"{profile.immersion_heater_kw} kW; its datasheet says "
            f"{published[profile.model_name]} kW. One invented constant used to stand for all five."
        )

    def test_the_f2040_has_no_immersion_heater_at_all(self):
        """Not "0 kW by default". The machine physically does not have one."""
        f2040 = NibeF2040Profile()

        assert f2040.immersion_heater_kw == 0.0 and not f2040.supports_immersion_heating, (
            "The F2040 is an outdoor monobloc. Its technical-specifications table has no "
            "immersion-heater row. The profile used to claim 'True # Larger immersion heaters'."
        )

    def test_the_simulator_falls_back_only_for_the_machine_that_has_none(self):
        """And it names that fallback an ASSUMPTION, because it is one."""
        for house in sim.HOUSES:
            published = house.profile.immersion_heater_kw
            if published > 0:
                assert house.immersion_heater_kw == published, (
                    f"{house.name} is simulated with a {house.immersion_heater_kw} kW immersion "
                    f"heater while its datasheet publishes {published} kW."
                )
            else:
                assert house.immersion_heater_kw == sim.ASSUMED_INDOOR_MODULE_IMMERSION_KW, (
                    "the F2040's backup heat is an assumption about the paired indoor module, and "
                    "the constant that supplies it must say so in its name"
                )
