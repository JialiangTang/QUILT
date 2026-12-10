"""One constant, differentiable bias offset generator per pruned MoE layer."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from ..pruned_experts import StepPrunedExperts


GENERATOR_MODES = {"pqc", "frozen_pqc", "fixed_classical", "classical_latent"}
ANSATZ_OPTIONS = {"ry_rz_cz", "rx_rz_cz", "ry_rz_cnot"}


class ZeroStateCircuit(nn.Module):
    """Small statevector PQC with deterministic expectation-value readout."""

    def __init__(
        self, num_qubits: int, depth: int, seed: int, device: torch.device,
        ansatz: str = "ry_rz_cz",
    ):
        super().__init__()
        if not 3 <= num_qubits <= 12:
            raise ValueError("num_qubits must be in [3, 12]")
        if depth < 1:
            raise ValueError("depth must be positive")
        if ansatz not in ANSATZ_OPTIONS:
            raise ValueError(f"Unsupported ansatz: {ansatz!r}")
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self.ansatz = ansatz
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        angles = (2 * torch.rand((depth, num_qubits, 2), generator=generator) - 1) * math.pi
        self.theta = nn.Parameter(angles.to(device=device, dtype=torch.float32))

        basis = torch.arange(1 << num_qubits, dtype=torch.long)
        bits = torch.stack(
            [((basis >> (num_qubits - qubit - 1)) & 1) for qubit in range(num_qubits)],
            dim=1,
        )
        self.register_buffer("z_signs", (1 - 2 * bits).to(device=device, dtype=torch.float32))
        odd_edges = torch.zeros(1 << num_qubits, dtype=torch.bool)
        for qubit in range(num_qubits):
            odd_edges ^= (bits[:, qubit] & bits[:, (qubit + 1) % num_qubits]).bool()
        self.register_buffer(
            "cz_signs", (1 - 2 * odd_edges.long()).to(device=device, dtype=torch.float32)
        )
        cnot_indices = []
        for control in range(num_qubits):
            target = (control + 1) % num_qubits
            cnot_indices.append(basis ^ (bits[:, control] << (num_qubits - target - 1)))
        self.register_buffer(
            "cnot_indices", torch.stack(cnot_indices).to(device=device), persistent=False
        )
        angle = math.pi / 4
        self.register_buffer(
            "readout_gate",
            torch.tensor(
                [[math.cos(angle / 2), -math.sin(angle / 2)],
                 [math.sin(angle / 2), math.cos(angle / 2)]],
                dtype=torch.complex64,
                device=device,
            ),
        )

    def _apply_one(self, state: torch.Tensor, gate: torch.Tensor, qubit: int) -> torch.Tensor:
        axes = (qubit, *(index for index in range(self.num_qubits) if index != qubit))
        inverse = tuple(axes.index(index) for index in range(self.num_qubits))
        shape = (2,) * self.num_qubits
        arranged = state.reshape(shape).permute(axes).reshape(2, -1)
        return (gate @ arranged).reshape(shape).permute(inverse).reshape(-1)

    def forward(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.theta.device.type, enabled=False):
            state = torch.zeros(
                1 << self.num_qubits, device=self.theta.device, dtype=torch.complex64
            )
            state[0] = 1
            for layer in range(self.depth):
                for qubit in range(self.num_qubits):
                    first_angle, rz_angle = self.theta[layer, qubit]
                    cosine = torch.cos(first_angle / 2)
                    sine = torch.sin(first_angle / 2)
                    if self.ansatz.startswith("rx_"):
                        diagonal = torch.complex(cosine, torch.zeros_like(cosine))
                        off_diagonal = torch.complex(torch.zeros_like(sine), -sine)
                        first_gate = torch.stack(
                            (torch.stack((diagonal, off_diagonal)),
                             torch.stack((off_diagonal, diagonal)))
                        )
                    else:
                        first_gate = torch.stack(
                            (torch.stack((cosine, -sine)), torch.stack((sine, cosine)))
                        ).to(torch.complex64)
                    phase = torch.complex(
                        torch.cos(rz_angle / 2), torch.sin(rz_angle / 2)
                    )
                    zero = torch.zeros_like(phase)
                    rz = torch.stack(
                        (torch.stack((phase.conj(), zero)), torch.stack((zero, phase)))
                    )
                    state = self._apply_one(state, first_gate, qubit)
                    state = self._apply_one(state, rz, qubit)
                if self.ansatz.endswith("_cnot"):
                    for control in range(self.num_qubits):
                        state = state.index_select(0, self.cnot_indices[control])
                else:
                    state = state * self.cz_signs
            for qubit in range(self.num_qubits):
                state = self._apply_one(state, self.readout_gate, qubit)
            probabilities = state.abs().square()
            return probabilities @ self.z_signs


class LayerBiasOffset(nn.Module):
    """Map one layer-level readout to all of its pruned expert offsets."""

    def __init__(
        self,
        num_pruned: int,
        hidden_size: int,
        num_qubits: int,
        depth: int,
        seed: int,
        mode: str,
        device: torch.device,
        ansatz: str = "ry_rz_cz",
    ) -> None:
        super().__init__()
        if mode not in GENERATOR_MODES:
            raise ValueError(f"Unsupported bias generator mode: {mode!r}")
        if num_pruned < 1 or hidden_size < 1:
            raise ValueError("num_pruned and hidden_size must be positive")
        self.mode = mode
        self.num_pruned = int(num_pruned)
        self.hidden_size = int(hidden_size)
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self.seed = int(seed)
        self.ansatz = ansatz
        if not 3 <= num_qubits <= 12 or depth < 1:
            raise ValueError("num_qubits must be in [3, 12] and depth must be positive")
        if mode == "fixed_classical":
            self.circuit = None
            fixed_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 2)
            initial_readout = (
                2 * torch.rand(num_qubits, generator=fixed_rng, dtype=torch.float32) - 1
            ).to(device)
        else:
            self.circuit = ZeroStateCircuit(num_qubits, depth, seed, device, ansatz)
            with torch.no_grad():
                initial_readout = self.circuit().detach()
        self.register_buffer(
            "fixed_readout",
            initial_readout.clone() if mode == "fixed_classical" else None,
        )
        if mode == "classical_latent":
            self.register_parameter(
                "latent", nn.Parameter(initial_readout.clone(), requires_grad=True)
            )
            self.circuit.theta.requires_grad_(False)
        else:
            self.register_parameter("latent", None)
            if mode == "frozen_pqc":
                self.circuit.theta.requires_grad_(False)

        output_size = num_pruned * hidden_size
        self.projection = nn.Linear(num_qubits, output_size, device=device, dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        initial_weight = torch.randn(
            (output_size, num_qubits), generator=generator, dtype=torch.float32
        ) * (0.02 / math.sqrt(num_qubits))
        with torch.no_grad():
            self.projection.weight.copy_(initial_weight.to(device))
            self.projection.bias.copy_(-F.linear(initial_readout, self.projection.weight))

    def readout(self) -> torch.Tensor:
        if self.mode == "classical_latent":
            return self.latent
        if self.mode == "fixed_classical":
            return self.fixed_readout
        return self.circuit()

    def forward(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.projection.weight.device.type, enabled=False):
            offset = self.projection(self.readout())
            return offset.reshape(self.num_pruned, self.hidden_size)


class GeneratedStepPrunedExperts(StepPrunedExperts):
    """Reuse STEP's packed expert runtime with a generated bias table."""

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        keep_ids: torch.Tensor,
        pruned_bias: torch.Tensor,
        num_experts: int,
        act_fn,
        *,
        num_qubits: int,
        depth: int,
        seed: int,
        mode: str,
        ansatz: str = "ry_rz_cz",
    ) -> None:
        super().__init__(
            gate_up_proj, down_proj, keep_ids, pruned_bias, num_experts, act_fn
        )
        self.pruned_bias.requires_grad_(False)
        pruned_ids = torch.where(self.pruned_mask)[0]
        self.register_buffer("pruned_ids", pruned_ids)
        self.bias_generator = LayerBiasOffset(
            num_pruned=int(pruned_ids.numel()),
            hidden_size=self.hidden_dim,
            num_qubits=num_qubits,
            depth=depth,
            seed=seed,
            mode=mode,
            device=self.pruned_bias.device,
            ansatz=ansatz,
        )

    @classmethod
    def from_step_module(
        cls,
        module: StepPrunedExperts,
        *,
        num_qubits: int,
        depth: int,
        seed: int,
        mode: str = "pqc",
        ansatz: str = "ry_rz_cz",
    ) -> "GeneratedStepPrunedExperts":
        if isinstance(module, GeneratedStepPrunedExperts):
            raise ValueError("The expert biases are already generated")
        return cls(
            gate_up_proj=module.gate_up_proj.detach(),
            down_proj=module.down_proj.detach(),
            keep_ids=module.keep_ids.detach(),
            pruned_bias=module.pruned_bias.detach().clone(),
            num_experts=module.num_experts,
            act_fn=module.act_fn,
            num_qubits=num_qubits,
            depth=depth,
            seed=seed,
            mode=mode,
            ansatz=ansatz,
        )

    def current_bias_table(self) -> torch.Tensor:
        return self.pruned_bias.float().index_add(
            0, self.pruned_ids, self.bias_generator()
        ).to(self.pruned_bias.dtype)

    def generator_metadata(self) -> dict:
        generator = self.bias_generator
        return {
            "name": {
                "pqc": "quantum_mean_offset",
                "frozen_pqc": "frozen_quantum_mean_offset",
                "fixed_classical": "fixed_classical_mean_offset",
                "classical_latent": "classical_latent_mean_offset",
            }[generator.mode],
            "num_qubits": generator.num_qubits,
            "depth": generator.depth,
            "seed": generator.seed,
            "ansatz": generator.ansatz if generator.circuit is not None else "none",
            "readout": (
                "seeded_uniform_fixed_classical_vector"
                if generator.mode == "fixed_classical"
                else "z_expectation_after_fixed_ry_pi_over_4"
            ),
            "entangler": (
                "none" if generator.mode == "fixed_classical"
                else "cnot_ring" if generator.ansatz.endswith("_cnot") else "cz_ring"
            ),
        }


def apply_generated_bias(
    model, *, num_qubits: int, depth: int, seed: int, mode: str,
    ansatz: str = "ry_rz_cz",
) -> dict[str, dict]:
    """Upgrade an existing mean-bias pruning to generated offsets."""

    from ..collector import discover_moe_layer_indices

    layer_meta: dict[str, dict] = {}
    for layer_idx in discover_moe_layer_indices(model):
        mlp = model.model.layers[layer_idx].mlp
        if not isinstance(mlp.experts, StepPrunedExperts):
            raise ValueError(f"Layer {layer_idx} does not have mean-bias pruning")
        mlp.experts = GeneratedStepPrunedExperts.from_step_module(
            mlp.experts,
            num_qubits=num_qubits,
            depth=depth,
            seed=seed + layer_idx,
            mode=mode,
            ansatz=ansatz,
        )
        layer_meta[str(layer_idx)] = mlp.experts.generator_metadata()
    return layer_meta
