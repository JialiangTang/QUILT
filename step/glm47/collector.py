"""Collect the statistics used by STEP on GLM-4.7-Flash.

The upstream STEP implementation assumes that every expert is a standalone
``nn.Module``. GLM-4.7-Flash stores all routed experts in two packed tensors, so
the original per-expert hooks cannot be used. This module hooks the packed
expert call instead and recomputes only the routed, critical-token expert
outputs needed for the statistics.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tqdm import tqdm


STATS_FORMAT_VERSION = 3
SUPPORTED_STATS_FORMAT_VERSIONS = {1, 2, STATS_FORMAT_VERSION}


def discover_moe_layer_indices(model) -> list[int]:
    """Return layers that use the packed GLM routed-expert implementation."""

    indices: list[int] = []
    for layer_idx, layer in enumerate(model.model.layers):
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if (
            experts is not None
            and hasattr(experts, "gate_up_proj")
            and hasattr(experts, "down_proj")
            and hasattr(mlp, "shared_experts")
        ):
            indices.append(layer_idx)
    if not indices:
        raise ValueError("No packed GLM MoE layers were found")
    return indices


def critical_token_mask(
    attention_weights: torch.Tensor,
    tau: float,
    valid_token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select the highest-attention keys for the last query in each sample.

    This follows the public STEP implementation: take the maximum attention
    over heads, use the final query position, and retain ``ceil(tau * T)`` key
    positions. The returned mask has shape ``[batch, key_length]``.
    """

    if attention_weights.ndim != 4:
        raise ValueError(
            "Expected attention weights shaped [batch, heads, query, key], "
            f"got {tuple(attention_weights.shape)}"
        )
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau}")

    scores = attention_weights.float().amax(dim=1)[:, -1, :]
    batch_size, key_length = scores.shape
    if valid_token_mask is None:
        valid_token_mask = torch.ones(
            (batch_size, key_length), dtype=torch.bool, device=scores.device
        )
    else:
        valid_token_mask = valid_token_mask.to(device=scores.device, dtype=torch.bool)
        if valid_token_mask.shape != scores.shape:
            raise ValueError(
                "attention_mask shape does not match attention keys: "
                f"{tuple(valid_token_mask.shape)} != {tuple(scores.shape)}"
            )

    selected = torch.zeros_like(valid_token_mask)
    for batch_idx in range(batch_size):
        valid_indices = torch.where(valid_token_mask[batch_idx])[0]
        if valid_indices.numel() == 0:
            continue
        keep_count = max(1, math.ceil(tau * valid_indices.numel()))
        local_scores = scores[batch_idx, valid_indices]
        chosen = torch.topk(local_scores, k=keep_count, largest=True).indices
        selected[batch_idx, valid_indices[chosen]] = True
    return selected


@dataclass
class LayerStatistics:
    selected_tokens: int
    hit_count: torch.Tensor
    weighted_norm_sum: torch.Tensor
    output_sum: torch.Tensor
    route_weight_sum: torch.Tensor
    route_weight_sq_sum: torch.Tensor
    output_sq_norm_sum: torch.Tensor
    output_norm_sum: torch.Tensor

    @classmethod
    def empty(cls, num_experts: int, hidden_size: int) -> "LayerStatistics":
        return cls(
            selected_tokens=0,
            hit_count=torch.zeros(num_experts, dtype=torch.float64),
            weighted_norm_sum=torch.zeros(num_experts, dtype=torch.float64),
            output_sum=torch.zeros((num_experts, hidden_size), dtype=torch.float32),
            route_weight_sum=torch.zeros(num_experts, dtype=torch.float64),
            route_weight_sq_sum=torch.zeros(num_experts, dtype=torch.float64),
            output_sq_norm_sum=torch.zeros(num_experts, dtype=torch.float64),
            output_norm_sum=torch.zeros(num_experts, dtype=torch.float64),
        )

    def scores(self) -> torch.Tensor:
        if self.selected_tokens == 0:
            raise ValueError("No critical tokens were collected")
        frequency = self.hit_count / float(self.selected_tokens)
        contribution = self.weighted_norm_sum / float(self.selected_tokens)
        return frequency * contribution

    def bias_values(self) -> torch.Tensor:
        denominator = self.hit_count.clamp_min(1.0).to(torch.float32).unsqueeze(1)
        values = self.output_sum / denominator
        values[self.hit_count == 0] = 0
        return values


class StepStatistics:
    """CPU-resident STEP accumulators for every GLM MoE layer."""

    def __init__(
        self,
        layer_indices: Iterable[int],
        num_experts: int,
        hidden_size: int,
        tau: float,
        model_type: str = "glm4_moe_lite",
        token_selector: Mapping[str, object] | None = None,
        available_statistics: Iterable[str] | None = None,
    ) -> None:
        self.layer_indices = list(layer_indices)
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.tau = float(tau)
        self.model_type = model_type
        self.token_selector = dict(
            token_selector or {"name": "attention_topk", "tau": self.tau}
        )
        self.available_statistics = set(
            available_statistics
            or {
                "hit_count",
                "weighted_norm_sum",
                "output_sum",
                "route_weight_sum",
                "route_weight_sq_sum",
                "output_sq_norm_sum",
                "output_norm_sum",
            }
        )
        self.layers = {
            layer_idx: LayerStatistics.empty(self.num_experts, self.hidden_size)
            for layer_idx in self.layer_indices
        }

    def save(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        tensors: dict[str, torch.Tensor] = {}
        layer_meta: dict[str, dict[str, int]] = {}
        for layer_idx, stats in self.layers.items():
            prefix = f"layers.{layer_idx}"
            tensors[f"{prefix}.hit_count"] = stats.hit_count.contiguous()
            tensors[f"{prefix}.weighted_norm_sum"] = stats.weighted_norm_sum.contiguous()
            tensors[f"{prefix}.output_sum"] = stats.output_sum.contiguous()
            tensors[f"{prefix}.route_weight_sum"] = stats.route_weight_sum.contiguous()
            tensors[f"{prefix}.route_weight_sq_sum"] = stats.route_weight_sq_sum.contiguous()
            tensors[f"{prefix}.output_sq_norm_sum"] = (
                stats.output_sq_norm_sum.contiguous()
            )
            tensors[f"{prefix}.output_norm_sum"] = stats.output_norm_sum.contiguous()
            tensors[f"{prefix}.bias_values"] = stats.bias_values().contiguous()
            tensors[f"{prefix}.scores"] = stats.scores().contiguous()
            layer_meta[str(layer_idx)] = {"selected_tokens": stats.selected_tokens}
        save_file(tensors, str(output_dir / "step_stats.safetensors"))
        manifest = {
            "format": "glm47-step-statistics",
            "format_version": STATS_FORMAT_VERSION,
            "model_type": self.model_type,
            "tau": self.tau,
            "token_selector": self.token_selector,
            "available_statistics": sorted(self.available_statistics),
            "num_experts": self.num_experts,
            "hidden_size": self.hidden_size,
            "layer_indices": self.layer_indices,
            "layers": layer_meta,
        }
        (output_dir / "step_stats.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return output_dir

    @classmethod
    def load(cls, input_dir: str | Path) -> "StepStatistics":
        input_dir = Path(input_dir)
        manifest = json.loads((input_dir / "step_stats.json").read_text(encoding="utf-8"))
        format_version = int(manifest.get("format_version", 1))
        if format_version not in SUPPORTED_STATS_FORMAT_VERSIONS:
            raise ValueError(f"Unsupported statistics format: {manifest}")
        if format_version == 1:
            available_statistics = {
                "hit_count",
                "weighted_norm_sum",
                "output_sum",
            }
        else:
            available_statistics = set(manifest.get("available_statistics", []))
        result = cls(
            layer_indices=manifest["layer_indices"],
            num_experts=manifest["num_experts"],
            hidden_size=manifest["hidden_size"],
            tau=manifest["tau"],
            model_type=manifest["model_type"],
            token_selector=manifest.get(
                "token_selector",
                {"name": "attention_topk", "tau": manifest["tau"]},
            ),
            available_statistics=available_statistics,
        )
        tensors = load_file(str(input_dir / "step_stats.safetensors"), device="cpu")
        for layer_idx in result.layer_indices:
            prefix = f"layers.{layer_idx}"
            hit_count = tensors[f"{prefix}.hit_count"]
            if f"{prefix}.output_sum" in tensors:
                output_sum = tensors[f"{prefix}.output_sum"]
            else:
                output_sum = (
                    tensors[f"{prefix}.bias_values"]
                    * hit_count.clamp_min(1).float().unsqueeze(1)
                )
            zeros = torch.zeros_like(hit_count, dtype=torch.float64)
            result.layers[layer_idx] = LayerStatistics(
                selected_tokens=int(manifest["layers"][str(layer_idx)]["selected_tokens"]),
                hit_count=hit_count,
                weighted_norm_sum=tensors[f"{prefix}.weighted_norm_sum"],
                output_sum=output_sum,
                route_weight_sum=tensors.get(
                    f"{prefix}.route_weight_sum", zeros.clone()
                ),
                route_weight_sq_sum=tensors.get(
                    f"{prefix}.route_weight_sq_sum", zeros.clone()
                ),
                output_sq_norm_sum=tensors.get(
                    f"{prefix}.output_sq_norm_sum", zeros.clone()
                ),
                output_norm_sum=tensors.get(
                    f"{prefix}.output_norm_sum", zeros.clone()
                ),
            )
        return result


@torch.no_grad()
def accumulate_packed_experts(
    module,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    critical_mask: torch.Tensor,
    stats: LayerStatistics,
) -> None:
    """Accumulate STEP statistics from one packed-expert invocation."""

    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    topk_indices = topk_indices.reshape(hidden_states.shape[0], -1)
    topk_weights = topk_weights.reshape_as(topk_indices)
    critical_mask = critical_mask.reshape(-1)
    if critical_mask.numel() != hidden_states.shape[0]:
        raise ValueError(
            "Critical-token mask does not align with expert inputs: "
            f"{critical_mask.numel()} != {hidden_states.shape[0]}"
        )

    critical_positions = torch.where(critical_mask)[0]
    stats.selected_tokens += int(critical_positions.numel())
    if critical_positions.numel() == 0:
        return

    selected_experts = topk_indices[critical_positions]
    selected_weights = topk_weights[critical_positions]
    for expert_idx_tensor in torch.unique(selected_experts):
        expert_idx = int(expert_idx_tensor.item())
        token_slot = torch.where(selected_experts == expert_idx)
        token_rows, route_slots = token_slot
        original_positions = critical_positions[token_rows]
        expert_inputs = hidden_states[original_positions]

        gate, up = F.linear(expert_inputs, module.gate_up_proj[expert_idx]).chunk(2, dim=-1)
        expert_outputs = module.act_fn(gate) * up
        expert_outputs = F.linear(expert_outputs, module.down_proj[expert_idx])
        route_weights = selected_weights[token_rows, route_slots].unsqueeze(1)
        expert_outputs_float = expert_outputs.float()
        route_weights_float = route_weights.float()

        stats.hit_count[expert_idx] += float(expert_outputs.shape[0])
        stats.output_sum[expert_idx] += expert_outputs_float.sum(dim=0).cpu()
        stats.route_weight_sum[expert_idx] += route_weights_float.sum().cpu()
        stats.route_weight_sq_sum[expert_idx] += route_weights_float.square().sum().cpu()
        stats.output_sq_norm_sum[expert_idx] += (
            expert_outputs_float.square().sum(dim=1).sum().cpu()
        )
        stats.output_norm_sum[expert_idx] += (
            torch.linalg.vector_norm(expert_outputs_float, dim=1).sum().cpu()
        )
        stats.weighted_norm_sum[expert_idx] += (
            torch.linalg.vector_norm(expert_outputs_float * route_weights_float, dim=1)
            .sum()
            .cpu()
        )


class Glm47StepCollector:
    """Hook-based STEP statistics collector for a loaded GLM-4.7-Flash model."""

    def __init__(self, model, tau: float = 0.5) -> None:
        if getattr(model.config, "model_type", None) != "glm4_moe_lite":
            raise ValueError(
                "Expected model_type='glm4_moe_lite', got "
                f"{getattr(model.config, 'model_type', None)!r}"
            )
        self.model = model
        self.tau = tau
        self.layer_indices = discover_moe_layer_indices(model)
        self.statistics = StepStatistics(
            layer_indices=self.layer_indices,
            num_experts=model.config.n_routed_experts,
            hidden_size=model.config.hidden_size,
            tau=tau,
            model_type=model.config.model_type,
        )
        self._handles = []
        self._critical_masks: dict[int, torch.Tensor] = {}
        self._input_attention_mask: torch.Tensor | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        for layer_idx in self.layer_indices:
            layer = self.model.model.layers[layer_idx]

            def attention_hook(_module, _inputs, output, idx=layer_idx):
                if not isinstance(output, (tuple, list)) or len(output) < 2:
                    raise RuntimeError(f"Layer {idx} attention did not return weights")
                attention_weights = output[1]
                if attention_weights is None:
                    raise RuntimeError(
                        f"Layer {idx} returned no attention weights. Load the model with "
                        "attn_implementation='eager' and call with output_attentions=True."
                    )
                valid_mask = self._input_attention_mask
                self._critical_masks[idx] = critical_token_mask(
                    attention_weights, self.tau, valid_token_mask=valid_mask
                )

            def experts_hook(module, inputs, _output, idx=layer_idx):
                if len(inputs) < 3:
                    raise RuntimeError(
                        f"Layer {idx} packed experts did not receive hidden/index/weight inputs"
                    )
                if self.tau == 1.0:
                    if self._input_attention_mask is None:
                        selected_mask = torch.ones(
                            inputs[0].shape[0], dtype=torch.bool, device=inputs[0].device
                        )
                    else:
                        selected_mask = self._input_attention_mask.reshape(-1).bool()
                else:
                    if idx not in self._critical_masks:
                        raise RuntimeError(f"Layer {idx} expert hook ran before its attention hook")
                    selected_mask = self._critical_masks.pop(idx)
                accumulate_packed_experts(
                    module=module,
                    hidden_states=inputs[0],
                    topk_indices=inputs[1],
                    topk_weights=inputs[2],
                    critical_mask=selected_mask,
                    stats=self.statistics.layers[idx],
                )

            if self.tau != 1.0:
                self._handles.append(layer.self_attn.register_forward_hook(attention_hook))
            self._handles.append(layer.mlp.experts.register_forward_hook(experts_hook))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._critical_masks.clear()

    @torch.inference_mode()
    def collect_batch(self, batch: Mapping[str, torch.Tensor]) -> None:
        if self._handles == []:
            raise RuntimeError("Collector is closed")
        input_device = self.model.get_input_embeddings().weight.device
        prepared = {key: value.to(input_device) for key, value in batch.items()}
        self._input_attention_mask = prepared.get("attention_mask")
        output = self.model(
            **prepared,
            output_attentions=self.tau != 1.0,
            use_cache=False,
            return_dict=True,
        )
        del output
        self._input_attention_mask = None
        if self._critical_masks:
            raise RuntimeError(
                f"Unconsumed critical-token masks after forward: {sorted(self._critical_masks)}"
            )

    def collect(self, dataloader, max_steps: int) -> StepStatistics:
        self.model.eval()
        iterator = iter(dataloader)
        try:
            for _ in tqdm(range(max_steps), desc="STEP statistics"):
                try:
                    batch = next(iterator)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"Calibration loader ended before {max_steps} steps"
                    ) from exc
                self.collect_batch(batch)
        finally:
            self.close()
        return self.statistics
