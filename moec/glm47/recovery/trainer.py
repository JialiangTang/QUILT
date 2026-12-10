"""Recovery trainer with explicit objective and parameter policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import torch
from tqdm import tqdm

from .objectives import create_objective
from .parameters import configure_trainable_parameters


@dataclass(frozen=True)
class RecoveryConfig:
    max_steps: int = 128
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    objective: str = "lm"
    trainable_parameters: str = "bias"
    gradient_clip_norm: float | None = None

    def validate(self) -> None:
        if self.max_steps < 0:
            raise ValueError("Recovery max_steps cannot be negative")
        if self.learning_rate <= 0:
            raise ValueError("Recovery learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("Recovery weight_decay cannot be negative")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive when set")


@dataclass
class RecoveryResult:
    config: dict
    losses: list[float]
    trainable_parameter_count: int

    def summary(self) -> dict:
        return {
            "config": self.config,
            "steps": len(self.losses),
            "first_loss": self.losses[0] if self.losses else None,
            "last_loss": self.losses[-1] if self.losses else None,
            "mean_loss": sum(self.losses) / len(self.losses) if self.losses else None,
            "min_loss": min(self.losses) if self.losses else None,
            "max_loss": max(self.losses) if self.losses else None,
            "losses": self.losses,
            "trainable_parameter_count": self.trainable_parameter_count,
        }


def train_recovery(
    model,
    dataloader,
    config: RecoveryConfig,
    on_step: Callable[[int, float], None] | None = None,
) -> RecoveryResult:
    config.validate()
    if config.max_steps == 0:
        return RecoveryResult(asdict(config), [], 0)
    trainable = configure_trainable_parameters(
        model, policy=config.trainable_parameters
    )
    if not trainable:
        raise ValueError("No trainable recovery parameters were found")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        eps=1e-6,
    )
    objective = create_objective(config.objective)
    input_device = model.get_input_embeddings().weight.device
    model.train()
    iterator = iter(dataloader)
    losses: list[float] = []
    for step in tqdm(range(config.max_steps), desc=f"Recovery/{objective.method_id}"):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
        prepared = {key: value.to(input_device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_available(),
        ):
            loss = objective.compute(model, prepared)
        loss.backward()
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(trainable, config.gradient_clip_norm)
        optimizer.step()
        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        if on_step is not None:
            on_step(step + 1, loss_value)
    model.eval()
    return RecoveryResult(
        config=asdict(config),
        losses=losses,
        trainable_parameter_count=sum(parameter.numel() for parameter in trainable),
    )
