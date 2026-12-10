"""Composite importance methods that combine independently interpretable signals."""

from __future__ import annotations

import torch

from .base import ImportanceScorer, rank_percentile, validate_weights


class RankFusionScorer(ImportanceScorer):
    method_id = "rank_fusion"

    def __init__(
        self, components: dict[str, ImportanceScorer], weights: dict[str, float]
    ):
        if set(components) != set(weights):
            raise ValueError(
                "Rank-fusion components and weights must use identical names"
            )
        if any(
            component.method_id == self.method_id for component in components.values()
        ):
            raise ValueError("rank_fusion cannot contain itself")
        self.components = dict(components)
        self.weights = validate_weights(weights)
        required: set[str] = set()
        for component in self.components.values():
            required.update(component.required_statistics)
        self.required_statistics = frozenset(required)

    def validate(self, statistics) -> None:
        super().validate(statistics)
        for component in self.components.values():
            component.validate(statistics)

    def score_layer(self, statistics) -> torch.Tensor:
        result = torch.zeros_like(statistics.hit_count, dtype=torch.float64)
        for name, component in self.components.items():
            result += self.weights[name] * rank_percentile(
                component.score_layer(statistics)
            )
        return result
