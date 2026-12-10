"""Routing-derived expert-importance methods."""

from __future__ import annotations

import torch

from .base import ImportanceScorer, positive_denominator


class FrequencyScorer(ImportanceScorer):
    method_id = "frequency_critical"
    required_statistics = frozenset({"hit_count"})

    def __init__(self, require_all_tokens: bool = False) -> None:
        self.require_all_tokens = bool(require_all_tokens)
        if self.require_all_tokens:
            self.method_id = "frequency_all"

    def validate(self, statistics) -> None:
        super().validate(statistics)
        if self.require_all_tokens:
            selector_name = statistics.token_selector.get("name")
            selector_tau = float(statistics.token_selector.get("tau", statistics.tau))
            if selector_name != "all" and selector_tau != 1.0:
                raise ValueError(
                    "frequency_all requires statistics collected from all valid tokens "
                    "(token selector 'all' or tau=1.0)"
                )

    def score_layer(self, statistics) -> torch.Tensor:
        denominator = positive_denominator(
            statistics.selected_tokens, "selected_tokens"
        )
        return statistics.hit_count / denominator


class RoutingMassScorer(ImportanceScorer):
    method_id = "routing_mass"
    required_statistics = frozenset({"route_weight_sum"})

    def score_layer(self, statistics) -> torch.Tensor:
        denominator = positive_denominator(
            statistics.selected_tokens, "selected_tokens"
        )
        return statistics.route_weight_sum / denominator
