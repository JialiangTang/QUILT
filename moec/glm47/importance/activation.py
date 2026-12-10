"""Activation-derived expert-importance methods."""

from __future__ import annotations

import torch

from .base import ImportanceScorer, positive_denominator


class ContributionScorer(ImportanceScorer):
    method_id = "contribution"
    required_statistics = frozenset({"weighted_norm_sum"})

    def score_layer(self, statistics) -> torch.Tensor:
        denominator = positive_denominator(
            statistics.selected_tokens, "selected_tokens"
        )
        return statistics.weighted_norm_sum / denominator


class StepProductScorer(ImportanceScorer):
    method_id = "step_product"
    required_statistics = frozenset({"hit_count", "weighted_norm_sum"})

    def score_layer(self, statistics) -> torch.Tensor:
        denominator = positive_denominator(
            statistics.selected_tokens, "selected_tokens"
        )
        frequency = statistics.hit_count / denominator
        contribution = statistics.weighted_norm_sum / denominator
        return frequency * contribution


class OutputVarianceScorer(ImportanceScorer):
    """Trace of the per-expert output covariance over routed critical tokens."""

    method_id = "output_variance"
    required_statistics = frozenset({"hit_count", "output_sum", "output_sq_norm_sum"})

    def score_layer(self, statistics) -> torch.Tensor:
        counts = statistics.hit_count.to(torch.float64)
        denominator = counts.clamp_min(1.0)
        mean_sq_norm = statistics.output_sq_norm_sum / denominator
        mean = statistics.output_sum.to(torch.float64) / denominator.unsqueeze(1)
        variance_trace = (mean_sq_norm - mean.square().sum(dim=1)).clamp_min(0.0)
        variance_trace[counts == 0] = 0
        return variance_trace
