"""Interfaces and validation shared by expert-importance methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Mapping

import torch

if TYPE_CHECKING:
    from ..collector import LayerStatistics, StepStatistics


class ImportanceScorer(ABC):
    """Compute one finite score per expert without mutating statistics."""

    method_id: str
    required_statistics: frozenset[str] = frozenset()

    def validate(self, statistics: "StepStatistics") -> None:
        missing = self.required_statistics - statistics.available_statistics
        if missing:
            raise ValueError(
                f"Importance method {self.method_id!r} requires missing statistics: "
                f"{sorted(missing)}. Recollect with statistics format v2."
            )

    @abstractmethod
    def score_layer(self, statistics: "LayerStatistics") -> torch.Tensor:
        """Return a one-dimensional CPU score tensor for one MoE layer."""

    def score(self, statistics: "StepStatistics") -> dict[int, torch.Tensor]:
        self.validate(statistics)
        result: dict[int, torch.Tensor] = {}
        for layer_idx in statistics.layer_indices:
            scores = (
                self.score_layer(statistics.layers[layer_idx]).detach().cpu().flatten()
            )
            if scores.numel() != statistics.num_experts:
                raise ValueError(
                    f"Method {self.method_id!r} produced {scores.numel()} scores for "
                    f"layer {layer_idx}; expected {statistics.num_experts}"
                )
            if not torch.isfinite(scores).all():
                raise ValueError(
                    f"Method {self.method_id!r} produced non-finite scores for layer "
                    f"{layer_idx}"
                )
            result[layer_idx] = scores
        return result


def positive_denominator(value: int | float, label: str) -> float:
    value = float(value)
    if value <= 0:
        raise ValueError(f"{label} must be positive, got {value}")
    return value


def rank_percentile(values: torch.Tensor) -> torch.Tensor:
    """Return deterministic [0, 1] ranks where larger input is better."""

    values = values.detach().cpu().flatten()
    count = values.numel()
    if count == 0:
        raise ValueError("Cannot rank an empty score tensor")
    ordered = sorted(range(count), key=lambda idx: (-float(values[idx]), idx))
    result = torch.empty(count, dtype=torch.float64)
    if count == 1:
        result[ordered[0]] = 1.0
        return result
    for rank, expert_idx in enumerate(ordered):
        result[expert_idx] = 1.0 - rank / float(count - 1)
    return result


def validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    clean = {name: float(weight) for name, weight in weights.items()}
    if not clean:
        raise ValueError("At least one component weight is required")
    if any(weight < 0 for weight in clean.values()):
        raise ValueError("Importance component weights must be non-negative")
    total = sum(clean.values())
    if total <= 0:
        raise ValueError("Importance component weights must sum to a positive value")
    return {name: weight / total for name, weight in clean.items()}
