"""Sparse packed-expert runtime for STEP-pruned GLM-4.7-Flash models."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F

from .collector import StepStatistics, discover_moe_layer_indices


def select_experts_to_keep(scores: torch.Tensor, preserve_n_experts: int) -> list[int]:
    """Select exactly ``preserve_n_experts`` with deterministic tie-breaking."""

    scores = scores.detach().cpu().flatten()
    if not 0 < preserve_n_experts <= scores.numel():
        raise ValueError(
            f"preserve_n_experts must be in [1, {scores.numel()}], got {preserve_n_experts}"
        )
    ordered = sorted(range(scores.numel()), key=lambda idx: (-float(scores[idx]), idx))
    return sorted(ordered[:preserve_n_experts])


class StepPrunedExperts(nn.Module):
    """Packed retained experts plus trainable output biases for pruned experts.

    Original expert IDs remain stable. The router still chooses among all
    experts; a retained ID executes its compact FFN weights, while a pruned ID
    returns its learned bias and therefore skips the expert FFN.
    """

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        keep_ids: torch.Tensor,
        pruned_bias: torch.Tensor,
        num_experts: int,
        act_fn,
    ) -> None:
        super().__init__()
        if keep_ids.ndim != 1:
            raise ValueError("keep_ids must be one-dimensional")
        if gate_up_proj.shape[0] != keep_ids.numel() or down_proj.shape[0] != keep_ids.numel():
            raise ValueError("Retained expert tensors do not match keep_ids")
        hidden_size = gate_up_proj.shape[-1]
        if pruned_bias.shape != (num_experts, hidden_size):
            raise ValueError(
                f"Expected pruned_bias {(num_experts, hidden_size)}, got {tuple(pruned_bias.shape)}"
            )

        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_size)
        self.intermediate_dim = int(down_proj.shape[-1])
        self.act_fn = act_fn
        self.gate_up_proj = nn.Parameter(gate_up_proj, requires_grad=False)
        self.down_proj = nn.Parameter(down_proj, requires_grad=False)
        self.pruned_bias = nn.Parameter(pruned_bias, requires_grad=True)

        keep_ids = keep_ids.to(dtype=torch.long)
        original_to_compact = torch.full(
            (self.num_experts,), -1, dtype=torch.long, device=keep_ids.device
        )
        original_to_compact[keep_ids] = torch.arange(
            keep_ids.numel(), dtype=torch.long, device=keep_ids.device
        )
        pruned_mask = original_to_compact < 0
        self.register_buffer("keep_ids", keep_ids)
        self.register_buffer("original_to_compact", original_to_compact)
        self.register_buffer("pruned_mask", pruned_mask)
        self._compact_lookup = tuple(int(index) for index in original_to_compact.cpu().tolist())

    @classmethod
    def from_module(
        cls,
        module,
        keep_ids: Iterable[int],
        bias_values: torch.Tensor,
    ) -> "StepPrunedExperts":
        keep_ids = torch.tensor(
            sorted(keep_ids), dtype=torch.long, device=module.gate_up_proj.device
        )
        num_experts = int(module.gate_up_proj.shape[0])
        if bias_values.shape != (num_experts, module.gate_up_proj.shape[-1]):
            raise ValueError("Bias statistics do not match the packed expert tensor")
        pruned_bias = bias_values.to(
            device=module.gate_up_proj.device, dtype=module.gate_up_proj.dtype
        ).clone()
        keep_mask = torch.zeros(num_experts, dtype=torch.bool, device=keep_ids.device)
        keep_mask[keep_ids] = True
        pruned_bias[keep_mask] = 0
        return cls(
            gate_up_proj=module.gate_up_proj.detach()[keep_ids].clone(),
            down_proj=module.down_proj.detach()[keep_ids].clone(),
            keep_ids=keep_ids,
            pruned_bias=pruned_bias,
            num_experts=num_experts,
            act_fn=module.act_fn,
        )

    @classmethod
    def from_tensors(
        cls,
        reference_module,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        keep_ids: torch.Tensor,
        pruned_bias: torch.Tensor,
    ) -> "StepPrunedExperts":
        device = reference_module.gate_up_proj.device
        dtype = reference_module.gate_up_proj.dtype
        return cls(
            gate_up_proj=gate_up_proj.to(device=device, dtype=dtype),
            down_proj=down_proj.to(device=device, dtype=dtype),
            keep_ids=keep_ids.to(device=device),
            pruned_bias=pruned_bias.to(device=device, dtype=dtype),
            num_experts=int(reference_module.gate_up_proj.shape[0]),
            act_fn=reference_module.act_fn,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        bias_table = self.current_bias_table()
        routes_per_token = top_k_index.shape[1]
        with torch.no_grad():
            flat_indices = top_k_index.reshape(-1)
            order = torch.argsort(flat_indices, stable=True)
            sorted_indices = flat_indices.index_select(0, order)
            counts = torch.bincount(sorted_indices, minlength=self.num_experts).cpu().tolist()
            sorted_tokens = order // routes_per_token
        sorted_weights = top_k_weights.reshape(-1).index_select(0, order)

        start = 0
        for expert_idx, count in enumerate(counts):
            if count == 0:
                continue
            stop = start + count
            token_idx = sorted_tokens[start:stop]
            route_weights = sorted_weights[start:stop, None]
            compact_idx = self._compact_lookup[expert_idx]
            if compact_idx >= 0:
                current_state = hidden_states.index_select(0, token_idx)
                gate, up = F.linear(
                    current_state, self.gate_up_proj[compact_idx]
                ).chunk(2, dim=-1)
                current_hidden_states = self.act_fn(gate) * up
                current_hidden_states = F.linear(
                    current_hidden_states, self.down_proj[compact_idx]
                )
            else:
                current_hidden_states = bias_table[expert_idx].unsqueeze(0).expand(
                    count, -1
                )
            current_hidden_states = current_hidden_states * route_weights
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
            start = stop
        return final_hidden_states

    def current_bias_table(self) -> torch.Tensor:
        """Return logical-expert indexed constant outputs for this forward."""

        return self.pruned_bias

    def extra_repr(self) -> str:
        return (
            f"original_experts={self.num_experts}, retained_experts={self.keep_ids.numel()}, "
            f"hidden_dim={self.hidden_dim}, intermediate_dim={self.intermediate_dim}"
        )


def apply_step_pruning(
    model,
    statistics: StepStatistics,
    preserve_n_experts: int,
    ranking_metric: str = "step",
) -> dict:
    """Backward-compatible fixed-per-layer pruning through the new policies."""

    from .importance import create_scorer
    from .replacement import apply_mean_output_bias
    from .selection import FixedPerLayerBudget, TopKExpertSelector

    scorer = create_scorer(ranking_metric)
    scores = scorer.score(statistics)
    budgets = FixedPerLayerBudget(preserve_n_experts).allocate(scores)
    keep_ids_by_layer = TopKExpertSelector().select(scores, budgets)
    manifest_layers = apply_mean_output_bias(model, statistics, keep_ids_by_layer)

    manifest = {
        "format": "glm47-step-overlay",
        "format_version": 1,
        "model_type": model.config.model_type,
        "tau": statistics.tau,
        "ranking_metric": ranking_metric,
        "importance_method": scorer.method_id,
        "budget": {
            "name": "fixed_per_layer",
            "preserve_n_experts": preserve_n_experts,
        },
        "selector": {"name": "topk", "tie_break": "expert_id"},
        "replacement": {"name": "mean_output_bias"},
        "preserve_n_experts": preserve_n_experts,
        "layers": manifest_layers,
    }
    model.config.step_pruning = manifest
    return manifest


def apply_pruning_plan(
    model,
    statistics: StepStatistics,
    keep_ids_by_layer: dict[int, list[int]],
    *,
    importance_method: str,
    budget: dict,
    selector: dict | None = None,
    replacement: str = "mean_output_bias",
) -> dict:
    """Apply an explicit selection plan produced by the experiment layer."""

    if replacement != "mean_output_bias":
        raise ValueError(f"Unsupported replacement policy: {replacement!r}")
    from .replacement import apply_mean_output_bias

    layers = apply_mean_output_bias(model, statistics, keep_ids_by_layer)
    manifest = {
        "format": "glm47-step-overlay",
        "format_version": 1,
        "model_type": model.config.model_type,
        "tau": statistics.tau,
        "importance_method": importance_method,
        "budget": dict(budget),
        "selector": dict(selector or {"name": "topk", "tie_break": "expert_id"}),
        "replacement": {"name": replacement},
        "layers": layers,
    }
    model.config.step_pruning = manifest
    return manifest


def prepare_bias_finetuning(model, train_router: bool = False) -> list[nn.Parameter]:
    """Freeze the model and enable STEP bias parameters (router is opt-in)."""

    from .recovery.parameters import configure_trainable_parameters

    policy = "bias_router" if train_router else "bias"
    return configure_trainable_parameters(model, policy=policy)
