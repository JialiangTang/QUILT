"""Trainable-parameter policies for post-pruning recovery."""

from __future__ import annotations

from torch import nn

from ..collector import discover_moe_layer_indices


SUPPORTED_PARAMETER_POLICIES = {
    "bias", "bias_router", "pqc_dense", "fixed_pqc_dense",
    "fixed_classical_dense", "classical_latent_dense",
    "grouped_pqc_dense", "observable_pqc_dense",
    "grouped_pqc_dense_router", "observable_pqc_dense_router",
}


def configure_trainable_parameters(model, policy: str = "bias") -> list[nn.Parameter]:
    """Freeze the model, then enable only parameters allowed by ``policy``."""

    if policy not in SUPPORTED_PARAMETER_POLICIES:
        raise ValueError(
            f"Unsupported trainable-parameter policy {policy!r}; "
            f"available: {sorted(SUPPORTED_PARAMETER_POLICIES)}"
        )
    from ..pruned_experts import StepPrunedExperts
    from ..replacement.quantum import GeneratedStepPrunedExperts
    from ..replacement.structured_quantum import StructuredStepPrunedExperts

    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable: list[nn.Parameter] = []
    seen: set[int] = set()

    def add(parameter: nn.Parameter) -> None:
        if id(parameter) not in seen:
            parameter.requires_grad = True
            trainable.append(parameter)
            seen.add(id(parameter))

    train_router = policy.endswith("_router")
    base_policy = policy.removesuffix("_router") if train_router else policy
    for layer_idx in discover_moe_layer_indices(model):
        mlp = model.model.layers[layer_idx].mlp
        if not isinstance(mlp.experts, StepPrunedExperts):
            raise ValueError(f"Layer {layer_idx} has not been STEP-pruned")
        if base_policy == "bias":
            if isinstance(mlp.experts, (GeneratedStepPrunedExperts, StructuredStepPrunedExperts)):
                raise ValueError(f"Layer {layer_idx} uses a generated bias, not direct bias")
            add(mlp.experts.pruned_bias)
        elif base_policy in {"grouped_pqc_dense", "observable_pqc_dense"}:
            if not isinstance(mlp.experts, StructuredStepPrunedExperts):
                raise ValueError(f"Layer {layer_idx} has no structured generated bias")
            generator = mlp.experts.bias_generator
            expected = "grouped_pqc" if base_policy == "grouped_pqc_dense" else "observable_pqc"
            if generator.mode != expected:
                raise ValueError(f"Layer {layer_idx} generator mode does not match {policy!r}")
            add(generator.circuit.theta)
            if generator.encoder is not None:
                for parameter in generator.encoder.parameters():
                    add(parameter)
            add(generator.projection.weight)
            add(generator.projection.bias)
        else:
            if not isinstance(mlp.experts, GeneratedStepPrunedExperts):
                raise ValueError(f"Layer {layer_idx} has no generated bias")
            generator = mlp.experts.bias_generator
            expected_mode = {
                "pqc_dense": "pqc",
                "fixed_pqc_dense": "frozen_pqc",
                "fixed_classical_dense": "fixed_classical",
                "classical_latent_dense": "classical_latent",
            }[base_policy]
            if generator.mode != expected_mode:
                raise ValueError(
                    f"Layer {layer_idx} generator mode {generator.mode!r} "
                    f"does not match policy {policy!r}"
                )
            if base_policy == "pqc_dense":
                add(generator.circuit.theta)
            elif base_policy == "classical_latent_dense":
                add(generator.latent)
            add(generator.projection.weight)
            add(generator.projection.bias)
        if train_router:
            for parameter in mlp.gate.parameters():
                add(parameter)
    return trainable
