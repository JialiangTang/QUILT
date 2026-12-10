"""Guard the CNOT and mean-anchor settings used by the paper experiment."""

import torch
from torch import nn
import torch.nn.functional as F
from types import SimpleNamespace

from step.glm47.checkpoint import load_step_overlay, save_step_overlay
from step.glm47.pruned_experts import StepPrunedExperts
from step.glm47.replacement.pauli_observable import pauli_term_count
from step.glm47.replacement.structured_quantum import StructuredBiasGenerator


def test_paper_generator_uses_1788_pauli_terms_and_zero_initial_offset():
    assert pauli_term_count(8, 3, "at_most") == 1788
    means = torch.randn(8, 16, generator=torch.Generator().manual_seed(7))
    generator = StructuredBiasGenerator(
        means,
        mode="observable_pqc",
        num_qubits=8,
        depth=2,
        seed=42,
        num_groups=4,
        grouping="balanced_mean_cosine",
        pauli_max_weight=3,
        pauli_weight_rule="at_most",
        encoder_hidden=32,
        coefficient_rank=16,
        ansatz="ry_rz_cnot",
    )
    assert generator.metadata()["entangler"] == "cnot_ring"
    torch.testing.assert_close(generator(means), torch.zeros_like(means), rtol=0, atol=0)


class _PackedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.arange(120, dtype=torch.float32).reshape(4, 6, 5))
        self.down_proj = nn.Parameter(torch.arange(60, dtype=torch.float32).reshape(4, 5, 3))
        self.act_fn = F.silu


def _model():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="glm4_moe_lite")
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module()])
    mlp = nn.Module()
    mlp.experts = _PackedExperts()
    mlp.shared_experts = nn.Identity()
    mlp.gate = nn.Linear(5, 4, bias=False)
    model.model.layers[0].mlp = mlp
    return model


def test_compact_overlay_restores_static_bias_and_router(tmp_path):
    trained = _model()
    means = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    trained.model.layers[0].mlp.experts = StepPrunedExperts.from_module(
        trained.model.layers[0].mlp.experts, [0, 2], means
    )
    overlay = save_step_overlay(trained, tmp_path / "overlay", "base-model")

    restored = _model()
    load_step_overlay(restored, overlay)
    source = trained.model.layers[0].mlp
    target = restored.model.layers[0].mlp
    torch.testing.assert_close(source.experts.current_bias_table(), target.experts.current_bias_table())
    torch.testing.assert_close(source.experts.gate_up_proj, target.experts.gate_up_proj)
    torch.testing.assert_close(source.experts.down_proj, target.experts.down_proj)
    torch.testing.assert_close(source.gate.weight, target.gate.weight)
