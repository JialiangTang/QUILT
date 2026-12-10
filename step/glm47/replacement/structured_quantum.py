"""Opt-in grouped and observable-encoded quantum expert bias generators."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from ..pruned_experts import StepPrunedExperts
from .pauli_observable import PAULI_BASIS_VERSION, PauliObservableReadout
from .quantum import ANSATZ_OPTIONS


STRUCTURED_MODES = {"grouped_pqc", "observable_pqc"}
GROUPING_METHOD = "balanced_mean_cosine"


def balanced_mean_groups(means: torch.Tensor, num_groups: int, seed: int) -> torch.Tensor:
    """Cluster fixed expert means with deterministic, capacity-limited assignments."""

    if means.ndim != 2:
        raise ValueError("Expected a two-dimensional expert mean table")
    count = int(means.shape[0])
    if not 1 <= num_groups <= count:
        raise ValueError("num_groups must be within the number of pruned experts")
    if num_groups == count:
        return torch.arange(count, device=means.device)
    features = F.normalize(means.detach().float().cpu(), dim=1, eps=1e-12)
    chosen = [int(seed) % count]
    while len(chosen) < num_groups:
        similarities = features @ features[chosen].T
        nearest_distance = 1 - similarities.max(dim=1).values
        nearest_distance[chosen] = -float("inf")
        chosen.append(int(nearest_distance.argmax().item()))
    centers = features[chosen]
    capacities = [count // num_groups + (group < count % num_groups) for group in range(num_groups)]
    previous = None
    for _ in range(12):
        similarity = (features @ centers.T).tolist()
        candidates = sorted(
            ((-similarity[expert][group], expert, group)
             for expert in range(count) for group in range(num_groups))
        )
        assignment = [-1] * count
        remaining = capacities.copy()
        for _, expert, group in candidates:
            if assignment[expert] == -1 and remaining[group] > 0:
                assignment[expert] = group
                remaining[group] -= 1
        if any(group < 0 for group in assignment):
            raise RuntimeError("Balanced expert grouping did not assign every expert")
        if assignment == previous:
            break
        previous = assignment
        centers = torch.stack([
            F.normalize(features[[i for i, value in enumerate(assignment) if value == group]].mean(0), dim=0)
            for group in range(num_groups)
        ])
    return torch.tensor(assignment, dtype=torch.long, device=means.device)


class BatchedZeroStateCircuit(nn.Module):
    """Configurable statevector ansatz, batched over expert states."""

    def __init__(
        self, num_states: int, num_qubits: int, depth: int, seed: int, device: torch.device,
        ansatz: str = "ry_rz_cz",
    ) -> None:
        super().__init__()
        if num_states < 1 or not 3 <= num_qubits <= 12 or depth < 1:
            raise ValueError("Invalid batched circuit dimensions")
        if ansatz not in ANSATZ_OPTIONS:
            raise ValueError(f"Unsupported ansatz: {ansatz!r}")
        self.num_states = int(num_states)
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self.ansatz = ansatz
        rng = torch.Generator(device="cpu").manual_seed(int(seed))
        angles = (2 * torch.rand((num_states, depth, num_qubits, 2), generator=rng) - 1) * math.pi
        self.theta = nn.Parameter(angles.to(device=device, dtype=torch.float32))

        basis = torch.arange(1 << num_qubits, dtype=torch.long)
        bits = torch.stack(
            [((basis >> (num_qubits - qubit - 1)) & 1) for qubit in range(num_qubits)],
            dim=1,
        )
        self.register_buffer("z_signs", (1 - 2 * bits).to(device=device, dtype=torch.float32), persistent=False)
        odd_edges = torch.zeros(1 << num_qubits, dtype=torch.bool)
        for qubit in range(num_qubits):
            odd_edges ^= (bits[:, qubit] & bits[:, (qubit + 1) % num_qubits]).bool()
        self.register_buffer(
            "cz_signs", (1 - 2 * odd_edges.long()).to(device=device, dtype=torch.float32), persistent=False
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
            persistent=False,
        )

    def _apply_one(self, state: torch.Tensor, gate: torch.Tensor, qubit: int) -> torch.Tensor:
        axes = (0, qubit + 1, *(index + 1 for index in range(self.num_qubits) if index != qubit))
        inverse = tuple(axes.index(index) for index in range(self.num_qubits + 1))
        shape = (self.num_states,) + (2,) * self.num_qubits
        arranged = state.reshape(shape).permute(axes).reshape(self.num_states, 2, -1)
        return torch.bmm(gate, arranged).reshape(shape).permute(inverse).reshape(self.num_states, -1)

    def statevector(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.theta.device.type, enabled=False):
            state = torch.zeros(
                (self.num_states, 1 << self.num_qubits),
                device=self.theta.device,
                dtype=torch.complex64,
            )
            state[:, 0] = 1
            for layer in range(self.depth):
                for qubit in range(self.num_qubits):
                    first_angle = self.theta[:, layer, qubit, 0]
                    rz_angle = self.theta[:, layer, qubit, 1]
                    cosine = torch.cos(first_angle / 2)
                    sine = torch.sin(first_angle / 2)
                    if self.ansatz.startswith("rx_"):
                        diagonal = torch.complex(cosine, torch.zeros_like(cosine))
                        off_diagonal = torch.complex(torch.zeros_like(sine), -sine)
                        first_gate = torch.stack(
                            (torch.stack((diagonal, off_diagonal), dim=-1),
                             torch.stack((off_diagonal, diagonal), dim=-1)), dim=-2
                        )
                    else:
                        first_gate = torch.stack(
                            (torch.stack((cosine, -sine), dim=-1),
                             torch.stack((sine, cosine), dim=-1)), dim=-2
                        ).to(torch.complex64)
                    phase = torch.complex(torch.cos(rz_angle / 2), torch.sin(rz_angle / 2))
                    zero = torch.zeros_like(phase)
                    rz = torch.stack(
                        (torch.stack((phase.conj(), zero), dim=-1),
                         torch.stack((zero, phase), dim=-1)), dim=-2
                    )
                    state = self._apply_one(state, first_gate, qubit)
                    state = self._apply_one(state, rz, qubit)
                if self.ansatz.endswith("_cnot"):
                    for control in range(self.num_qubits):
                        state = state.index_select(1, self.cnot_indices[control])
                else:
                    state = state * self.cz_signs
            return state

    def z_readout(self) -> torch.Tensor:
        state = self.statevector()
        fixed_gate = self.readout_gate.expand(self.num_states, -1, -1)
        for qubit in range(self.num_qubits):
            state = self._apply_one(state, fixed_gate, qubit)
        return state.abs().square() @ self.z_signs


class GroupedProjection(nn.Module):
    """One 8-to-hidden affine map per group, indexed by fixed expert assignment."""

    def __init__(
        self, num_groups: int, hidden_size: int, readout_size: int, seed: int, device: torch.device
    ) -> None:
        super().__init__()
        rng = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
        weight = torch.randn(
            (num_groups, hidden_size, readout_size), generator=rng, dtype=torch.float32
        ) * (0.02 / math.sqrt(readout_size))
        self.weight = nn.Parameter(weight.to(device))
        self.bias = nn.Parameter(torch.zeros((num_groups, hidden_size), device=device, dtype=torch.float32))

    def forward(self, readout: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        selected = self.weight.index_select(0, group_ids)
        return torch.einsum("nhq,nq->nh", selected, readout) + self.bias.index_select(0, group_ids)


class PauliCoefficientEncoder(nn.Module):
    """Trainable low-rank map from one expert mean to all Pauli coefficients."""

    def __init__(
        self,
        hidden_size: int,
        num_qubits: int,
        num_terms: int,
        encoder_hidden: int,
        coefficient_rank: int,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 3)
            network = nn.Sequential(
                nn.Linear(hidden_size, encoder_hidden, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(encoder_hidden, num_qubits * coefficient_rank, dtype=torch.float32),
            )
        self.network = network.to(device)
        rng = torch.Generator(device="cpu").manual_seed(int(seed) + 2)
        basis = torch.randn((coefficient_rank, num_terms), generator=rng) / math.sqrt(num_terms)
        self.basis = nn.Parameter(basis.to(device=device, dtype=torch.float32))
        self.num_qubits = num_qubits
        self.coefficient_rank = coefficient_rank

    def forward(self, means: torch.Tensor) -> torch.Tensor:
        latent = self.network(means).reshape(-1, self.num_qubits, self.coefficient_rank)
        coefficients = torch.einsum("nqr,rp->nqp", latent, self.basis)
        return F.normalize(torch.tanh(coefficients), p=2, dim=-1, eps=1e-6)


class StructuredBiasGenerator(nn.Module):
    """Produce distinct static offsets for removed experts while sharing dense heads."""

    def __init__(
        self,
        means: torch.Tensor,
        *,
        mode: str,
        num_qubits: int,
        depth: int,
        seed: int,
        num_groups: int | None,
        grouping: str,
        pauli_max_weight: int,
        pauli_weight_rule: str,
        encoder_hidden: int,
        coefficient_rank: int,
        group_ids: torch.Tensor | None = None,
        ansatz: str = "ry_rz_cz",
    ) -> None:
        super().__init__()
        if mode not in STRUCTURED_MODES:
            raise ValueError(f"Unsupported structured generator mode: {mode!r}")
        if means.ndim != 2 or means.shape[0] < 1 or means.shape[1] < 1:
            raise ValueError("Expected a nonempty [pruned_experts, hidden_size] mean table")
        if mode == "grouped_pqc" and num_groups is None:
            raise ValueError("Grouped PQC requires num_groups")
        if grouping != GROUPING_METHOD:
            raise ValueError(f"Unsupported expert grouping: {grouping!r}")
        if mode == "observable_pqc" and (
            num_qubits > 8 or encoder_hidden < 1 or coefficient_rank < 1
        ):
            raise ValueError("Observable PQC requires <= 8 qubits and positive encoder dimensions")

        self.mode = mode
        self.num_pruned, self.hidden_size = map(int, means.shape)
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self.seed = int(seed)
        self.ansatz = ansatz
        self.grouping = grouping
        self.dense_sharing = "per_expert" if num_groups is None else "grouped"
        self.num_groups = self.num_pruned if num_groups is None else int(num_groups)
        self.pauli_max_weight = int(pauli_max_weight)
        self.pauli_weight_rule = pauli_weight_rule
        self.encoder_hidden = int(encoder_hidden)
        self.coefficient_rank = int(coefficient_rank)
        if not 1 <= self.num_groups <= self.num_pruned:
            raise ValueError("num_groups must be within the number of pruned experts")
        if group_ids is None:
            groups = (
                torch.arange(self.num_pruned, device=means.device)
                if num_groups is None
                else balanced_mean_groups(means, self.num_groups, seed)
            )
        else:
            groups = group_ids.to(device=means.device, dtype=torch.long).detach().clone()
        if groups.shape != (self.num_pruned,) or torch.unique(groups).tolist() != list(range(self.num_groups)):
            raise ValueError("group_ids must cover each group exactly within pruned expert order")
        self.register_buffer("group_ids", groups)

        state_count = self.num_pruned if mode == "grouped_pqc" else 1
        self.circuit = BatchedZeroStateCircuit(
            state_count, num_qubits, depth, seed, means.device, ansatz
        )
        if mode == "observable_pqc":
            self.observables = PauliObservableReadout(
                num_qubits, pauli_max_weight, pauli_weight_rule, means.device
            )
            terms = len(self.observables.words)
            self.encoder = PauliCoefficientEncoder(
                self.hidden_size, num_qubits, terms, encoder_hidden,
                coefficient_rank, seed, means.device,
            )
            scale = means.detach().float().square().mean().sqrt().clamp_min(1e-6)
            self.register_buffer("input_scale", scale)
        else:
            self.observables = None
            self.encoder = None
            self.register_buffer("input_scale", None)
        self.projection = GroupedProjection(
            self.num_groups, self.hidden_size, num_qubits, seed, means.device
        )
        with torch.no_grad():
            initial_projection = self.projection(self.readout(means.float()), self.group_ids)
        self.register_buffer("initial_projection", initial_projection.detach().clone())

    def readout(self, means: torch.Tensor) -> torch.Tensor:
        if self.mode == "grouped_pqc":
            return self.circuit.z_readout()
        state = self.circuit.statevector()[0]
        pauli_values = self.observables(state)
        terms = pauli_values.numel()
        coefficients = self.encoder(means.float() / self.input_scale)
        if coefficients.shape != (self.num_pruned, self.num_qubits, terms):
            raise RuntimeError("Observable encoder produced an invalid coefficient shape")
        return torch.einsum("nqp,p->nq", coefficients, pauli_values)

    def forward(self, means: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=means.device.type, enabled=False):
            return self.projection(self.readout(means.float()), self.group_ids) - self.initial_projection

    def metadata(self) -> dict:
        result = {
            "name": {
                "grouped_pqc": "grouped_quantum_mean_offset",
                "observable_pqc": "observable_quantum_mean_offset",
            }[self.mode],
            "num_qubits": self.num_qubits,
            "depth": self.depth,
            "seed": self.seed,
            "ansatz": self.ansatz,
            "num_groups": self.num_groups,
            "dense_sharing": self.dense_sharing,
            "grouping": self.grouping,
            "readout": (
                "per_expert_z_expectation_after_fixed_ry_pi_over_4"
                if self.mode == "grouped_pqc" else "encoded_pauli_linear_combination"
            ),
            "entangler": "cnot_ring" if self.ansatz.endswith("_cnot") else "cz_ring",
        }
        if self.mode == "observable_pqc":
            result.update({
                "encoder_hidden": self.encoder_hidden,
                "coefficient_rank": self.coefficient_rank,
                "pauli_max_weight": self.pauli_max_weight,
                "pauli_weight_rule": self.pauli_weight_rule,
                "pauli_basis_version": PAULI_BASIS_VERSION,
                "pauli_basis_count": len(self.observables.words),
                "pauli_basis_sha256": self.observables.basis_sha256,
            })
        return result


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
