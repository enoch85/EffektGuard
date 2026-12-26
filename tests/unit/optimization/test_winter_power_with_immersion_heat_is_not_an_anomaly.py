"""A winter reading with the immersion heater running is normal, not an every-cycle warning.

typical_electrical_range_kw is the compressor draw alone (0.27-2.06 kW). The validator compared
the whole-machine reading against it and flagged "exceeds max" on every cold cycle where the
immersion heater was doing its job. The machine's plausible ceiling is all the heat its compressor
and immersion heater make: below it, immersion-range draw is normal; above it, the reading is
implausible for the hardware. That is a debug line, not a warning: the configured sensor is often
the whole house.
"""

from unittest.mock import MagicMock

from custom_components.effektguard.models.nibe import NibeF750Profile, NibeF1155Profile
from custom_components.effektguard.optimization.decision_engine import DecisionEngine


def _engine(profile=NibeF750Profile) -> DecisionEngine:
    engine = DecisionEngine.__new__(DecisionEngine)
    engine.heat_pump_model = profile()
    return engine


def test_compressor_plus_elpatron_draw_is_valid_and_quiet():
    # 2.0 kW compressor + 3.5 kW delivery-setting immersion: a cold January morning.
    result = _engine()._validate_power_consumption(5.5, outdoor_temp=-10.0)

    assert result["valid"] is True
    assert result["warning"] is None, (
        f"A draw the machine's own immersion heater fully explains was flagged: "
        f"{result['warning']!r}. This fired every cycle, all winter."
    )


def test_a_ground_source_pump_at_full_speed_is_not_flagged():
    """Its rating points are at 50 Hz, so the power range they give is not the most it draws."""
    pump = NibeF1155Profile()
    most = pump.max_heat_output_kw + pump.immersion_heater_kw  # no pump draws more than its heat

    result = _engine(NibeF1155Profile)._validate_power_consumption(most, outdoor_temp=-10.0)

    assert result["valid"] is True
    assert result["warning"] is None


def test_a_draw_no_f750_can_produce_is_flagged():
    # Ceiling is (4.99 of heat + immersion 3.5) x margin = 10.19 kW; 12 kW is not this machine.
    result = _engine()._validate_power_consumption(12.0, outdoor_temp=-10.0)

    assert result["valid"] is False
    assert result["warning"] is not None
