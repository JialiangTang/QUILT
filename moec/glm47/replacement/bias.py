"""Bias-based replacement policies."""

from __future__ import annotations

from ..collector import discover_moe_layer_indices


def apply_mean_output_bias(
    model,
    statistics,
    keep_ids_by_layer: dict[int, list[int]],
) -> dict[str, dict[str, list[int]]]:
    """Keep compact expert weights and replace removed IDs by mean outputs."""

    # Local import avoids coupling the stable runtime class to policy modules.
    from ..pruned_experts import StepPrunedExperts

    layer_indices = discover_moe_layer_indices(model)
    if layer_indices != statistics.layer_indices:
        raise ValueError(
            "Model MoE layers do not match statistics: "
            f"{layer_indices} != {statistics.layer_indices}"
        )
    if set(layer_indices) != set(keep_ids_by_layer):
        raise ValueError("Replacement plan must include every MoE layer exactly once")

    manifest_layers: dict[str, dict[str, list[int]]] = {}
    all_experts = set(range(statistics.num_experts))
    for layer_idx in layer_indices:
        keep_ids = sorted(int(expert) for expert in keep_ids_by_layer[layer_idx])
        if len(keep_ids) != len(set(keep_ids)):
            raise ValueError(f"Layer {layer_idx} keep_ids contain duplicates")
        if not keep_ids or not set(keep_ids).issubset(all_experts):
            raise ValueError(f"Layer {layer_idx} keep_ids are empty or out of range")
        pruned_ids = sorted(all_experts - set(keep_ids))
        original = model.model.layers[layer_idx].mlp.experts
        model.model.layers[layer_idx].mlp.experts = StepPrunedExperts.from_module(
            original,
            keep_ids=keep_ids,
            bias_values=statistics.layers[layer_idx].bias_values(),
        )
        manifest_layers[str(layer_idx)] = {
            "keep_ids": keep_ids,
            "pruned_ids": pruned_ids,
        }
    return manifest_layers
