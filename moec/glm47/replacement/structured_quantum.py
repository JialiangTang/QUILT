"""GLM packed-expert adapter for shared quantum bias generation."""

from __future__ import annotations

import torch

from ..pruned_experts import StepPrunedExperts
from moec.quantum.structured import GROUPING_METHOD, StructuredBiasGenerator


class StructuredStepPrunedExperts(StepPrunedExperts):
    """Use the existing packed expert forward with an opt-in generated table."""

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        keep_ids: torch.Tensor,
        pruned_bias: torch.Tensor,
        num_experts: int,
        act_fn,
        *,
        mode: str,
        num_qubits: int,
        depth: int,
        seed: int,
        num_groups: int | None,
        grouping: str = GROUPING_METHOD,
        pauli_max_weight: int = 3,
        pauli_weight_rule: str = "at_most",
        encoder_hidden: int = 32,
        coefficient_rank: int = 16,
        group_ids: torch.Tensor | None = None,
        ansatz: str = "ry_rz_cz",
    ) -> None:
        super().__init__(gate_up_proj, down_proj, keep_ids, pruned_bias, num_experts, act_fn)
        self.pruned_bias.requires_grad_(False)
        pruned_ids = torch.where(self.pruned_mask)[0]
        self.register_buffer("pruned_ids", pruned_ids)
        self.bias_generator = StructuredBiasGenerator(
            self.pruned_bias.detach().index_select(0, pruned_ids),
            mode=mode,
            num_qubits=num_qubits,
            depth=depth,
            seed=seed,
            num_groups=num_groups,
            grouping=grouping,
            pauli_max_weight=pauli_max_weight,
            pauli_weight_rule=pauli_weight_rule,
            encoder_hidden=encoder_hidden,
            coefficient_rank=coefficient_rank,
            group_ids=group_ids,
            ansatz=ansatz,
        )

    @classmethod
    def from_step_module(cls, module: StepPrunedExperts, **options) -> "StructuredStepPrunedExperts":
        if not isinstance(module, StepPrunedExperts) or hasattr(module, "bias_generator"):
            raise ValueError("Expected a mean-bias STEP module without a generator")
        return cls(
            module.gate_up_proj.detach(),
            module.down_proj.detach(),
            module.keep_ids.detach(),
            module.pruned_bias.detach().clone(),
            module.num_experts,
            module.act_fn,
            **options,
        )

    def current_bias_table(self) -> torch.Tensor:
        means = self.pruned_bias.float().index_select(0, self.pruned_ids)
        return self.pruned_bias.float().index_add(
            0, self.pruned_ids, self.bias_generator(means)
        ).to(self.pruned_bias.dtype)

    def generator_metadata(self) -> dict:
        return self.bias_generator.metadata()


def apply_structured_generated_bias(model, **options) -> dict[str, dict]:
    """Add the selected structured generator to every STEP-pruned MoE layer."""

    from ..collector import discover_moe_layer_indices

    layer_meta = {}
    seed = int(options.get("seed", 42))
    configured = {key: value for key, value in options.items() if key != "seed"}
    layers = discover_moe_layer_indices(model)
    for layer_idx in layers:
        experts = model.model.layers[layer_idx].mlp.experts
        if not isinstance(experts, StepPrunedExperts) or hasattr(experts, "bias_generator"):
            raise ValueError(f"Layer {layer_idx} has no unused mean-bias STEP module")
        num_groups = configured.get("num_groups")
        if num_groups is not None and num_groups > int(experts.pruned_mask.sum()):
            raise ValueError(f"Layer {layer_idx} has fewer pruned experts than num_groups")
    for layer_idx in layers:
        mlp = model.model.layers[layer_idx].mlp
        mlp.experts = StructuredStepPrunedExperts.from_step_module(
            mlp.experts, seed=seed + layer_idx, **configured
        )
        layer_meta[str(layer_idx)] = mlp.experts.generator_metadata()
    return layer_meta
