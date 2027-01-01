"""Compatibility imports for scripts written before the core package split."""

from src.core.config import (
    comparable_training_options,
    load_recipe_yaml,
    read_training_recipe,
    validate_training_options,
    validate_training_recipe,
)

__all__ = (
    "comparable_training_options", "load_recipe_yaml", "read_training_recipe",
    "validate_training_options", "validate_training_recipe",
)
