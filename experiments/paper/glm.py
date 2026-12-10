"""GLM calibration and MAN-mask construction for the recovery experiments."""

from __future__ import annotations

import torch

from step.glm47.collector import Glm47StepCollector, discover_moe_layer_indices
from step.glm47.pruned_experts import StepPrunedExperts, select_experts_to_keep


@torch.inference_mode()
def calibrate(model, score_blocks, mean_blocks, progress):
    """Measure MAN scores and unweighted expert output means in separate passes."""
    device = model.get_input_embeddings().weight.device

    def collect(blocks, stage):
        collector = Glm47StepCollector(model, tau=1.0)
        try:
            for index, block in enumerate(blocks, 1):
                collector.collect_batch({"input_ids": block[None].to(device)})
                if index % 8 == 0:
                    progress(None, f"{stage} {index}/{len(blocks)}")
        finally:
            collector.close()
        return collector.statistics

    scores = collect(score_blocks, "score")
    means = collect(mean_blocks, "mean")
    table = {}
    for layer in scores.layer_indices:
        score_stats = scores.layers[layer]
        mean_stats = means.layers[layer]
        count = score_stats.hit_count.clamp_min(1)
        table[layer] = {
            "man": (score_stats.output_norm_sum / count).float(),
            "reap": (score_stats.weighted_norm_sum / count).float(),
            "means": mean_stats.bias_values().float(),
            "hits": score_stats.hit_count,
            "mean_hits": mean_stats.hit_count,
        }
    return table


def replace(model, table, keep, arm):
    """Apply a fixed MAN/REAP mask and mean-bias initialization."""
    layers = {}
    for index in discover_moe_layer_indices(model):
        if index not in table:
            raise KeyError(f"Missing calibration statistics for MoE layer {index}")
        stats = table[index]
        score = stats["reap" if arm == "reap" else "man"]
        keep_ids = select_experts_to_keep(score, keep)
        means = stats["means"].clone()
        means[keep_ids] = 0
        layer = model.model.layers[index].mlp
        layer.experts = StepPrunedExperts.from_module(layer.experts, keep_ids, means)
        layers[index] = layer
    return layers
