"""Bias-only optimization used by STEP after expert replacement."""

from __future__ import annotations

from .recovery.trainer import RecoveryConfig, train_recovery


def finetune_step_biases(
    model,
    dataloader,
    max_steps: int = 128,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.1,
    train_router: bool = False,
) -> list[float]:
    """Backward-compatible wrapper around the configurable recovery trainer."""

    result = train_recovery(
        model,
        dataloader,
        RecoveryConfig(
            max_steps=max_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            objective="lm",
            trainable_parameters="bias_router" if train_router else "bias",
        ),
    )
    return result.losses
