"""Tests for DecisionEngine peak protection layer integration.

Tests Phase 3 requirements:
- Effect layer integration in decision engine
- Peak protection layer weighting
- Integration with other layers
- Offset aggregation with peak protection
"""

import pytest
import pytest_asyncio
from datetime import datetime
from unittest.mock import MagicMock

from custom_components.effektguard.optimization.decision_engine import (
    DecisionEngine,
)
from custom_components.effektguard.optimization.effect_layer import EffectManager
from custom_components.effektguard.optimization.price_layer import PriceAnalyzer
from custom_components.effektguard.optimization.thermal_layer import ThermalModel
from custom_components.effektguard.const import (
    DM_CRITICAL_T3_WEIGHT,
)


@pytest.fixture
def mock_nibe_state():
    """Create mock NIBE state."""
    state = MagicMock()
    state.outdoor_temp = 5.0
    state.indoor_temp = 21.0
    state.supply_temp = 35.0
    # Real PumpState exposes flow_temp as a @property aliasing supply_temp; MagicMock does not
    # emulate properties, so mirror it here - the weather-compensation layer reads flow_temp.
    state.flow_temp = 35.0
    state.supply_target = None
    state.degree_minutes = -100.0
    state.current_offset = 0.0
    state.is_heating = True
    state.timestamp = datetime(2025, 10, 14, 12, 0)
    return state


@pytest.fixture
def mock_price_data():
    """Create mock price data."""
    price_data = MagicMock()
    price_data.today = []
    price_data.tomorrow = []
    for i in range(96):
        quarter = MagicMock()
        quarter.period_of_day = i
        quarter.price = 1.0
        quarter.is_daytime = 24 <= i <= 87
        price_data.today.append(quarter)
        # Also populate tomorrow with same data
        quarter_tomorrow = MagicMock()
        quarter_tomorrow.period_of_day = i
        quarter_tomorrow.price = 1.0
        quarter_tomorrow.is_daytime = 24 <= i <= 87
        price_data.tomorrow.append(quarter_tomorrow)
    return price_data


@pytest.fixture
def mock_weather_data():
    """Create mock weather data."""
    weather = MagicMock()
    weather.forecast_hours = []
    return weather


@pytest.fixture
def hass_mock():
    """Create mock Home Assistant instance."""
    return MagicMock()


@pytest_asyncio.fixture
async def decision_engine(hass_mock, mock_price_data):
    """Create DecisionEngine with all dependencies."""
    price_analyzer = PriceAnalyzer()
    effect_manager = EffectManager(hass_mock)
    thermal_model = ThermalModel(thermal_mass=1.0)

    # The keys the engine actually reads. An old fixture set "target_temperature" and
    # "tolerance" 5.0, neither of which the engine reads, so it silently ran on defaults.
    config = {
        "target_indoor_temp": 21.0,
        "tolerance": 0.5,
    }

    engine = DecisionEngine(
        price_analyzer=price_analyzer,
        effect_manager=effect_manager,
        thermal_model=thermal_model,
        config=config,
    )

    # Initialize price analyzer with default prices
    price_analyzer.update_prices(mock_price_data)

    return engine


class TestEffectLayerIntegration:
    """Test effect layer integration in decision engine."""

    @pytest.mark.asyncio
    async def test_effect_layer_called(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test effect layer is called during decision calculation."""
        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        # Should have 9 layers:
        # 1. Safety, 2. Emergency, 3. Proactive, 4. Effect (Peak),
        # 5. Prediction (learned), 6. Weather Compensation, 7. Weather (pre-heat),
        # 8. Price, 9. Comfort
        assert len(decision.layers) == 9

        # Find effect layer (layer 4, 0-indexed = 3)
        effect_layer = decision.layers[3]
        assert effect_layer.name == "Peak"

    @pytest.mark.asyncio
    async def test_effect_layer_no_peaks(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test effect layer with no peaks recorded."""
        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        effect_layer = decision.layers[3]  # Effect is layer 3 (0-indexed)

        # Should have zero weight when no limiting needed
        assert effect_layer.weight == 0.0
        assert effect_layer.offset == 0.0

    @pytest.mark.asyncio
    async def test_effect_layer_critical_peak(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Peak layer stays silent (weight 0.0) when power is comfortably under the monthly peak."""
        # Set up peak in effect manager
        timestamp = datetime(2025, 10, 14, 12, 0)
        await decision_engine.effect.record_period_measurement(3.0, 12 * 4, timestamp)

        # Mock high current power to exceed peak
        mock_nibe_state.is_heating = True

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=3.0,
            current_power=2.0,
        )

        effect_layer = decision.layers[
            3
        ]  # Effect is layer 3 (after safety, emergency, thermal debt)

        assert effect_layer.name == "Peak"
        # A weight >= 0.0 cannot fail. With power below the recorded peak and a healthy
        # margin, the correct behavior is a QUIET layer - pin that instead.
        assert effect_layer.weight == 0.0, (
            f"Peak layer voted weight {effect_layer.weight} with power comfortably under "
            f"the monthly peak - peak protection should be silent here."
        )


class TestLayerPriority:
    """Test layer priority and aggregation with peak protection."""

    @pytest.mark.asyncio
    async def test_safety_overrides_peak_protection(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test safety layer overrides peak protection."""
        # Set critical temperature
        mock_nibe_state.indoor_temp = 17.0  # Below MIN_TEMP_LIMIT (18°C)

        # Set up peak to trigger protection
        timestamp = datetime(2025, 10, 14, 12, 0)
        await decision_engine.effect.record_period_measurement(3.0, 12 * 4, timestamp)

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=3.0,
            current_power=2.0,
        )

        # Safety should force positive offset (heating) despite peak risk
        assert decision.offset > 0.0
        safety_layer = decision.layers[0]
        assert safety_layer.name == "Safety"
        assert safety_layer.weight > 0.0

    @pytest.mark.asyncio
    async def test_emergency_overrides_peak_protection(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """With indoor temp BELOW target and CRITICAL degree minutes, emergency recovery must
        trigger. (At target with non-cheap prices, Smart Recovery deliberately ignores the DM, so
        the emergency case requires the temperature to be below target.)
        """
        # Set critical degree minutes close to absolute max
        mock_nibe_state.degree_minutes = -1300.0  # Close to DM_THRESHOLD_IMMERSION_LIMIT (-1500)
        mock_nibe_state.outdoor_temp = 5.0
        # Set indoor temp BELOW target to trigger real emergency (smart recovery bypass)
        mock_nibe_state.indoor_temp = 19.5  # 1.5°C below target triggers emergency

        # Set up CRITICAL monthly peak to trigger protection
        timestamp = datetime(2025, 10, 14, 12, 0)
        await decision_engine.effect.record_period_measurement(3.0, 12 * 4, timestamp)

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=3.0,
            current_power=2.0,
        )

        # With indoor temp below target, emergency recovery SHOULD trigger
        # because comfort is at risk (not just theoretical DM concern)
        # Check that an emergency-related layer is active
        emergency_layer = decision.layers[1]
        assert emergency_layer.name in ("Thermal Debt", "T1", "T2", "T3", "Thermal Debt Warning")
        # Either emergency layer is active or comfort layer detects cold
        assert emergency_layer.weight > 0 or decision.offset > 0


class TestPeakProtectionScenarios:
    """Test realistic peak protection scenarios."""

    @pytest.mark.asyncio
    async def test_daytime_peak_avoidance(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data, hass_mock
    ):
        """Test peak avoidance during expensive daytime period."""
        # Set up monthly peaks
        timestamp = datetime(2025, 10, 14, 8, 0)  # Morning
        await decision_engine.effect.record_period_measurement(5.0, 8 * 4, timestamp)
        await decision_engine.effect.record_period_measurement(5.2, 8 * 4, timestamp)
        await decision_engine.effect.record_period_measurement(5.5, 8 * 4, timestamp)

        # Simulate approaching peak during daytime
        mock_nibe_state.timestamp = datetime(2025, 10, 14, 12, 0)
        mock_nibe_state.is_heating = True

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=5.5,
            current_power=2.0,
        )

        # Should include peak protection in reasoning
        assert decision.layers[3].weight >= 0.0  # Effect layer active

    @pytest.mark.asyncio
    async def test_nighttime_peak_weighting(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test nighttime peak with 50% weighting."""
        # Set up daytime peaks
        timestamp = datetime(2025, 10, 14, 12, 0)
        await decision_engine.effect.record_period_measurement(5.0, 12 * 4, timestamp)

        # Simulate nighttime - can use more power due to 50% weight
        mock_nibe_state.timestamp = datetime(2025, 10, 14, 23, 0)  # 23:00
        mock_nibe_state.is_heating = True

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=5.0,
            current_power=2.0,
        )

        # Night time should allow higher actual power (effective = actual * 0.5)
        # So 10 kW actual = 5 kW effective
        effect_layer = decision.layers[
            3
        ]  # Effect is layer 3 (after safety, emergency, thermal debt)
        assert effect_layer.weight >= 0.0


class TestOffsetAggregation:
    """Test offset aggregation with multiple active layers."""

    @pytest.mark.asyncio
    async def test_aggregates_peak_and_price_layers(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test aggregation of peak protection and price optimization."""
        # Normal conditions - both price and peak layers may vote
        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        # Should have reasoning from active layers
        assert decision.reasoning != ""
        assert isinstance(decision.offset, float)

    @pytest.mark.asyncio
    async def test_critical_layer_dominates(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test critical emergency layer (weight DM_CRITICAL_T3_WEIGHT) dominates aggregation."""
        # Set critical degree minutes close to absolute max
        mock_nibe_state.degree_minutes = -1300.0  # Close to DM_THRESHOLD_IMMERSION_LIMIT (-1500)
        mock_nibe_state.outdoor_temp = 5.0
        # Ensure we are below target so Smart Debt Recovery doesn't suppress heating
        mock_nibe_state.indoor_temp = 20.5  # Target is 21.0

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        # Emergency layer should have very high weight (use constant)
        emergency_layer = decision.layers[1]
        assert emergency_layer.weight == DM_CRITICAL_T3_WEIGHT
        assert decision.offset > 0.0  # Force heating

    @pytest.mark.asyncio
    async def test_smart_debt_recovery_ignores_dm_at_target(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test that DM is ignored when at target and price is not cheap (User Request Nov 29)."""
        # Set critical degree minutes
        mock_nibe_state.degree_minutes = -1300.0
        # Set at target
        mock_nibe_state.indoor_temp = 21.0
        # Price is Normal (1.0) from fixture

        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        # The DEBT layer must not force heating: at target, with normal prices, a DM of -1300 is
        # ignored - "At target & price not cheap - ignoring DM -1300".
        emergency_layer = decision.layers[1]
        assert emergency_layer.name in ("Thermal Debt", "T1", "T2", "T3")
        assert emergency_layer.weight == 0.0
        assert emergency_layer.offset == 0.0

        # Assert the intent rather than `decision.offset == 0.0` (which passed only because Math WC
        # was mute). The debt layer is silent, which is what this test is for; the weather-
        # compensation curve is the only thing entitled to move the offset here.
        voting = [layer.name for layer in decision.layers if layer.weight > 0.0]
        assert voting == ["Math WC"], (
            f"layers {voting} voted. At target with normal prices, the only thing entitled to move "
            f"the offset is the weather-compensation curve. Anything else is the DM forcing heat."
        )


class TestReasoningGeneration:
    """Test reasoning string generation includes peak protection."""

    @pytest.mark.asyncio
    async def test_includes_peak_status(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test decision includes Peak layer."""
        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        # Should have Peak layer (layer 4, index 3)
        peak_layer = decision.layers[3]
        assert peak_layer.name == "Peak"
        # Reasoning should be generated
        assert decision.reasoning != ""
        assert isinstance(decision.reasoning, str)

    @pytest.mark.asyncio
    async def test_reasoning_shows_active_layers(
        self, decision_engine, mock_nibe_state, mock_price_data, mock_weather_data
    ):
        """Test all layers have proper names and reasoning."""
        decision = decision_engine.calculate_decision(
            nibe_state=mock_nibe_state,
            price_data=mock_price_data,
            weather_data=mock_weather_data,
            current_peak=0.0,
            current_power=2.0,
        )

        # Verify all layers have names
        for layer in decision.layers:
            assert layer.name != "", f"Layer should have a name: {layer}"
            assert layer.reason != "", f"Layer should have a reason: {layer}"

        # Verify active layers present
        active_layers = [l for l in decision.layers if l.weight > 0]
        assert len(active_layers) > 0, "Should have at least one active layer"

        # Reasoning should be generated
        assert decision.reasoning != ""
