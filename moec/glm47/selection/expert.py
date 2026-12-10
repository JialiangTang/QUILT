"""Expert selection policies."""

from __future__ import annotations

from collections.abc import Mapping

import torch


class TopKExpertSelector:
    method_id = "topk"

    def select(
        self,
        scores: Mapping[int, torch.Tensor],
        budgets: Mapping[int, int],
    ) -> dict[int, list[int]]:
        if set(scores) != set(budgets):
            raise ValueError("Score layers and budget layers must match")
        keep_ids: dict[int, list[int]] = {}
        for layer_idx in sorted(scores):
            layer_scores = scores[layer_idx].detach().cpu().flatten()
            keep_count = int(budgets[layer_idx])
            if not 0 < keep_count <= layer_scores.numel():
                raise ValueError(
                    f"Invalid keep count {keep_count} for layer {layer_idx} with "
                    f"{layer_scores.numel()} experts"
                )
            ordered = sorted(
                range(layer_scores.numel()),
                key=lambda expert: (-float(layer_scores[expert]), expert),
            )
            keep_ids[layer_idx] = sorted(ordered[:keep_count])
        return keep_ids
