"""Replacement policies for removed GLM experts."""

from .bias import apply_mean_output_bias

__all__ = ["apply_mean_output_bias"]
