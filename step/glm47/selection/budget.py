"""Allocate expert counts independently from importance scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch


class BudgetAllocator(ABC):
    method_id: str

    @abstractmethod
    def allocate(self, scores: Mapping[int, torch.Tensor]) -> dict[int, int]:
        """Return the number of experts retained in every layer."""


class FixedPerLayerBudget(BudgetAllocator):
    method_id = "fixed_per_layer"

    def __init__(self, preserve_n_experts: int) -> None:
        self.preserve_n_experts = int(preserve_n_experts)

    def allocate(self, scores: Mapping[int, torch.Tensor]) -> dict[int, int]:
        if not scores:
            raise ValueError("Cannot allocate an empty score mapping")
        budgets: dict[int, int] = {}
        for layer_idx, layer_scores in scores.items():
            expert_count = int(layer_scores.numel())
            if not 0 < self.preserve_n_experts <= expert_count:
                raise ValueError(
                    f"preserve_n_experts must be in [1, {expert_count}] for layer "
                    f"{layer_idx}, got {self.preserve_n_experts}"
                )
            budgets[int(layer_idx)] = self.preserve_n_experts
        return budgets


def _robust_zscore(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().cpu().to(torch.float64).flatten()
    median = values.median()
    mad = (values - median).abs().median()
    if float(mad) > 0:
        return (values - median) / (1.4826 * mad)
    std = values.std(unbiased=False)
    if float(std) > 0:
        return (values - values.mean()) / std
    return torch.zeros_like(values)


class GlobalBudget(BudgetAllocator):
    """Allocate a global count after robust per-layer score normalization."""

    method_id = "global"

    def __init__(
        self,
        total_experts: int,
        min_per_layer: int = 1,
        max_per_layer: int | None = None,
    ) -> None:
        self.total_experts = int(total_experts)
        self.min_per_layer = int(min_per_layer)
        self.max_per_layer = None if max_per_layer is None else int(max_per_layer)

    def allocate(self, scores: Mapping[int, torch.Tensor]) -> dict[int, int]:
        if not scores:
            raise ValueError("Cannot allocate an empty score mapping")
        layer_indices = sorted(scores)
        layer_sizes = {layer: int(scores[layer].numel()) for layer in layer_indices}
        maxima = {
            layer: min(
                layer_sizes[layer],
                (
                    self.max_per_layer
                    if self.max_per_layer is not None
                    else layer_sizes[layer]
                ),
            )
            for layer in layer_indices
        }
        if self.min_per_layer < 1:
            raise ValueError("min_per_layer must be positive")
        if any(self.min_per_layer > maxima[layer] for layer in layer_indices):
            raise ValueError("min_per_layer exceeds a layer maximum")
        minimum_total = self.min_per_layer * len(layer_indices)
        maximum_total = sum(maxima.values())
        if not minimum_total <= self.total_experts <= maximum_total:
            raise ValueError(
                f"total_experts must be in [{minimum_total}, {maximum_total}], "
                f"got {self.total_experts}"
            )

        budgets = {layer: self.min_per_layer for layer in layer_indices}
        candidates: list[tuple[float, int, int]] = []
        for layer in layer_indices:
            normalized = _robust_zscore(scores[layer])
            ordered = sorted(
                range(layer_sizes[layer]),
                key=lambda expert: (-float(normalized[expert]), expert),
            )
            for rank in range(self.min_per_layer, maxima[layer]):
                expert = ordered[rank]
                candidates.append((float(normalized[expert]), layer, expert))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, layer, _ in candidates[: self.total_experts - minimum_total]:
            budgets[layer] += 1
        if sum(budgets.values()) != self.total_experts:
            raise AssertionError("Global expert budget was not conserved")
        return budgets


def create_budget_allocator(config: Mapping[str, object]) -> BudgetAllocator:
    name = str(config.get("name", "fixed_per_layer"))
    if name == "fixed_per_layer":
        if "preserve_n_experts" not in config:
            raise ValueError("fixed_per_layer requires preserve_n_experts")
        return FixedPerLayerBudget(int(config["preserve_n_experts"]))
    if name == "global":
        if "total_experts" not in config:
            raise ValueError("global budget requires total_experts")
        return GlobalBudget(
            total_experts=int(config["total_experts"]),
            min_per_layer=int(config.get("min_per_layer", 1)),
            max_per_layer=(
                None
                if config.get("max_per_layer") is None
                else int(config["max_per_layer"])
            ),
        )
    raise ValueError(f"Unknown budget allocator: {name!r}")
