"""Centralized environment variable management for llm.asm.

This module provides a consistent way to access environment variables
with validation, defaults, and type conversion.
"""

import os
from pathlib import Path
from typing import Any


class ConfigError(Exception):
    """Raised when configuration is invalid or missing."""

    pass


class Config:
    """Centralized configuration manager."""

    def __init__(self) -> None:
        """Initialize configuration from environment variables."""
        self._cache: dict[str, Any] = {}

    def get(
        self,
        key: str,
        default: Any = None,
        required: bool = False,
        type_cast: type | None = None,
    ) -> Any:
        """Get a configuration value from environment.

        Args:
            key: Environment variable name
            default: Default value if not set
            required: If True, raise ConfigError when not set
            type_cast: Optional type to cast the value to (str, int, float, bool, Path)

        Returns:
            Configuration value

        Raises:
            ConfigError: If required variable is not set or type conversion fails
        """
        if key in self._cache:
            return self._cache[key]

        value = os.environ.get(key)

        if value is None:
            if required:
                raise ConfigError(f"Required environment variable {key} is not set")
            value = default

        if value is None:
            return None

        # Type conversion
        converted_value: Any = value
        if type_cast is not None:
            try:
                if type_cast is bool:
                    converted_value = self._str_to_bool(str(value))
                elif type_cast is Path:
                    converted_value = Path(str(value))
                else:
                    converted_value = type_cast(value)
            except (ValueError, TypeError) as e:
                raise ConfigError(
                    f"Failed to convert {key}={value!r} to {type_cast.__name__}: {e}"
                ) from e

        self._cache[key] = converted_value
        return converted_value

    def get_int(self, key: str, default: int = 0, required: bool = False) -> int:
        """Get an integer configuration value."""
        result = self.get(key, default=default, required=required, type_cast=int)
        return int(result) if result is not None else 0

    def get_float(self, key: str, default: float = 0.0, required: bool = False) -> float:
        """Get a float configuration value."""
        result = self.get(key, default=default, required=required, type_cast=float)
        return float(result) if result is not None else 0.0

    def get_bool(self, key: str, default: bool = False, required: bool = False) -> bool:
        """Get a boolean configuration value."""
        result = self.get(key, default=default, required=required, type_cast=bool)
        return bool(result) if result is not None else False

    def get_path(self, key: str, default: Path | None = None, required: bool = False) -> Path:
        """Get a path configuration value."""
        result = self.get(key, default=default, required=required, type_cast=Path)
        return Path(result) if result is not None else Path()

    def get_str(self, key: str, default: str = "", required: bool = False) -> str:
        """Get a string configuration value."""
        result = self.get(key, default=default, required=required, type_cast=str)
        return str(result) if result is not None else ""

    @staticmethod
    def _str_to_bool(value: str) -> bool:
        """Convert string to boolean."""
        value_lower = value.lower()
        if value_lower in ("true", "1", "yes", "on", "y"):
            return True
        if value_lower in ("false", "0", "no", "off", "n"):
            return False
        raise ValueError(f"Cannot convert {value!r} to boolean")

    def clear_cache(self) -> None:
        """Clear the configuration cache."""
        self._cache.clear()


# Global configuration instance
_config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return _config


# Convenience functions for common environment variables
def get_model_path() -> Path | None:
    """Get the model path from environment."""
    return _config.get_path("LLM_ASM_MODEL")


def get_config_path() -> Path | None:
    """Get the configuration path from environment."""
    return _config.get_path("LLM_ASM_CONFIG")


def is_debug_mode() -> bool:
    """Check if debug mode is enabled."""
    return _config.get_bool("LLM_ASM_DEBUG", default=False)


def get_hf_token() -> str | None:
    """Get Hugging Face token from environment."""
    return _config.get_str("HF_TOKEN")


def get_openai_api_key() -> str | None:
    """Get OpenAI API key from environment."""
    return _config.get_str("OPENAI_API_KEY")
