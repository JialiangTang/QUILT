"""Recovery objectives, kept independent from optimizer and data policy."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class RecoveryObjective(ABC):
    method_id: str

    @abstractmethod
    def compute(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return one scalar loss tensor."""


class CausalLanguageModelObjective(RecoveryObjective):
    method_id = "lm"

    def compute(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        output = model(**batch, use_cache=False, return_dict=True)
        if output.loss is None:
            raise ValueError("Recovery batch must include labels for LM loss")
        return output.loss


def create_objective(name: str) -> RecoveryObjective:
    if name == "lm":
        return CausalLanguageModelObjective()
    raise ValueError(
        f"Unsupported recovery objective {name!r}. The first architecture stage "
        "implements 'lm'; distillation objectives plug into this registry next."
    )
