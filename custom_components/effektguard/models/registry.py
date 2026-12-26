"""Heat pump model registry for brand-specific profiles.

Central registry that manages all supported heat pump models across manufacturers.
Allows lookup by model ID and provides discovery of supported models.
"""

from string import digits

from ..const import DEFAULT_HEAT_PUMP_MODEL
from .base import HeatPumpProfile


class HeatPumpModelRegistry:
    """Central registry for all supported heat pump models."""

    _models: dict[str, type[HeatPumpProfile]] = {}

    @classmethod
    def register(cls, model_id: str):
        """Decorator to register a heat pump model profile.

        Args:
            model_id: Unique identifier (e.g., "nibe_f750", "nibe_s1255")

        Returns:
            Decorator function
        """

        def decorator(profile_class: type[HeatPumpProfile]):
            cls._models[model_id] = profile_class
            return profile_class

        return decorator

    @classmethod
    def get_model(cls, model_id: str) -> HeatPumpProfile:
        """Get model profile instance by ID.

        Args:
            model_id: Model identifier

        Returns:
            HeatPumpProfile instance

        Raises:
            ValueError: If model not found
        """
        if model_id not in cls._models:
            raise ValueError(f"Unknown heat pump model: {model_id}")
        return cls._models[model_id]()

    @classmethod
    def get_model_or_default(cls, model_id: str | None) -> HeatPumpProfile:
        """Get model profile instance by ID, or the default model's when the ID is unknown."""
        return cls.get_model(model_id if model_id in cls._models else DEFAULT_HEAT_PUMP_MODEL)

    @classmethod
    def get_supported_models(cls) -> list[str]:
        """Get list of all supported model IDs.

        Returns:
            List of model ID strings
        """
        return list(cls._models.keys())

    @classmethod
    def get_models_by_manufacturer(cls, manufacturer: str) -> list[str]:
        """Get models for specific manufacturer.

        Args:
            manufacturer: Manufacturer name (e.g., "NIBE", "Vaillant")

        Returns:
            List of model IDs for that manufacturer
        """
        return [
            model_id
            for model_id, profile_class in cls._models.items()
            if profile_class().manufacturer.upper() == manufacturer.upper()
        ]

    @classmethod
    def get_model_labels(cls, manufacturer: str | None = None) -> dict[str, str]:
        """Get the models as the setup lists them, by brand and series.

        Args:
            manufacturer: Only the models of this brand

        Returns:
            Dict mapping model ID to label, e.g. "NIBE F1155 (GSHP)"
        """
        return {
            model_id: f"{profile.manufacturer} {profile.model_name} ({profile.setup_note})"
            for model_id, profile in sorted(
                cls._models.items(), key=lambda item: item[0].rstrip(digits)
            )
            if manufacturer in (None, profile.manufacturer)
        }
