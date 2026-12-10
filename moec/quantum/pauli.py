"""Deterministic Pauli bases and differentiable statevector expectations."""

from __future__ import annotations

import hashlib
from itertools import combinations, product
from math import comb

import torch
from torch import nn


PAULI_BASIS_VERSION = "weight_lexicographic_v1"
MAX_PAULI_TERMS = 8192


def pauli_term_count(num_qubits: int, max_weight: int, weight_rule: str) -> int:
    if num_qubits < 1 or not 1 <= max_weight <= num_qubits:
        raise ValueError("pauli_max_weight must be in [1, num_qubits]")
    if weight_rule not in {"at_most", "exact"}:
        raise ValueError("pauli_weight_rule must be 'at_most' or 'exact'")
    weights = range(1, max_weight + 1) if weight_rule == "at_most" else (max_weight,)
    return sum(comb(num_qubits, weight) * 3**weight for weight in weights)


def pauli_strings(
    num_qubits: int, max_weight: int, weight_rule: str = "at_most"
) -> tuple[str, ...]:
    """Enumerate non-identity I/X/Y/Z words in a stable order."""

    if pauli_term_count(num_qubits, max_weight, weight_rule) > MAX_PAULI_TERMS:
        raise ValueError(f"Pauli basis exceeds the {MAX_PAULI_TERMS}-term limit")
    weights = range(1, max_weight + 1) if weight_rule == "at_most" else (max_weight,)
    words = []
    for weight in weights:
        for positions in combinations(range(num_qubits), weight):
            for operators in product("XYZ", repeat=weight):
                word = ["I"] * num_qubits
                for position, operator in zip(positions, operators):
                    word[position] = operator
                words.append("".join(word))
    return tuple(words)


def pauli_basis_sha256(words: tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(words).encode("ascii")).hexdigest()


class PauliObservableReadout(nn.Module):
    """Return <psi|P_j|psi> for every predetermined Pauli word P_j."""

    def __init__(
        self,
        num_qubits: int,
        max_weight: int,
        weight_rule: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_qubits = int(num_qubits)
        self.max_weight = int(max_weight)
        self.weight_rule = weight_rule
        self.words = pauli_strings(num_qubits, max_weight, weight_rule)
        self.basis_sha256 = pauli_basis_sha256(self.words)
        dimension = 1 << num_qubits
        flip_masks = []
        phase_masks = []
        y_counts = []
        for word in self.words:
            flip_mask = phase_mask = y_count = 0
            for qubit, operator in enumerate(word):
                bit_mask = 1 << (num_qubits - qubit - 1)
                if operator in "XY":
                    flip_mask |= bit_mask
                if operator in "YZ":
                    phase_mask |= bit_mask
                if operator == "Y":
                    y_count += 1
            flip_masks.append(flip_mask)
            phase_masks.append(phase_mask)
            y_counts.append(y_count)

        basis = torch.arange(dimension, dtype=torch.long)
        flips = torch.tensor(flip_masks, dtype=torch.long)
        phases = torch.tensor(phase_masks, dtype=torch.long)
        parity = torch.zeros((len(self.words), dimension), dtype=torch.long)
        for bit in range(num_qubits):
            parity ^= ((phases[:, None] >> bit) & 1) * ((basis[None, :] >> bit) & 1)
        powers_of_i = torch.tensor([1 + 0j, 1j, -1 + 0j, -1j])
        phase = (1 - 2 * parity).to(torch.complex64)
        phase *= powers_of_i[torch.tensor(y_counts) % 4, None]
        self.register_buffer("flip_indices", (basis[None, :] ^ flips[:, None]).to(device), persistent=False)
        self.register_buffer("phase", phase.to(device), persistent=False)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape != (1 << self.num_qubits,):
            raise ValueError("Pauli readout expects one statevector")
        return (
            state.conj()[self.flip_indices] * self.phase * state.unsqueeze(0)
        ).sum(dim=-1).real
