"""Train and evaluate frozen-GLM recovery biases on labeled choice tasks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ChoiceExample:
    context: tuple[int, ...]
    choices: tuple[tuple[int, ...], ...]
    gold: int


def load_choice_examples(path: Path, tokenizer) -> list[ChoiceExample]:
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            raw = json.loads(line)
            context = tuple(tokenizer.encode(raw["prompt"], add_special_tokens=False))
            choices = tuple(
                tuple(tokenizer.encode(choice, add_special_tokens=False))
                for choice in raw["choices"]
            )
            gold = int(raw["gold"])
            if not context or len(choices) < 2 or any(not choice for choice in choices):
                raise ValueError(f"Empty context or choice at {path}:{line_number}")
            if not 0 <= gold < len(choices):
                raise ValueError(f"Invalid gold index at {path}:{line_number}")
            examples.append(ChoiceExample(context, choices, gold))
    if not examples:
        raise ValueError(f"No choice examples in {path}")
    return examples


def _score_continuations(
    model,
    pairs: list[tuple[tuple[int, ...], tuple[int, ...]]],
    *,
    max_length: int,
) -> torch.Tensor:
    """Match lm-eval 0.3.0's separately tokenized continuation log likelihood."""

    input_rows = []
    target_rows = []
    offsets = []
    for context, continuation in pairs:
        if not context or not continuation or len(continuation) > max_length:
            raise ValueError("Invalid context or continuation length")
        row = (context + continuation)[-(max_length + 1) : -1]
        if len(row) < len(continuation):
            raise ValueError("Context is too short to score this continuation")
        input_rows.append(row)
        target_rows.append(continuation)
        offsets.append(len(row) - len(continuation))

    device = model.get_input_embeddings().weight.device
    longest = max(map(len, input_rows))
    input_ids = torch.zeros((len(input_rows), longest), dtype=torch.long, device=device)
    for index, row in enumerate(input_rows):
        input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)

    hidden = model.model(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state
    selected = torch.cat(
        [hidden[index, offset : offset + len(target)] for index, (offset, target) in enumerate(zip(offsets, target_rows))],
        dim=0,
    )
    targets = torch.tensor(
        [token for row in target_rows for token in row], dtype=torch.long, device=device
    )
    logits = model.lm_head(selected).float()
    token_log_probs = -F.cross_entropy(logits, targets, reduction="none")
    scores = []
    cursor = 0
    for target in target_rows:
        end = cursor + len(target)
        scores.append(token_log_probs[cursor:end].sum())
        cursor = end
    return torch.stack(scores)


def correct_answer_loss(model, examples: list[ChoiceExample], *, max_length: int = 2048) -> torch.Tensor:
    pairs = [(example.context, example.choices[example.gold]) for example in examples]
    return -_score_continuations(model, pairs, max_length=max_length).mean()


@torch.no_grad()
def evaluate_choices(
    model,
    examples: list[ChoiceExample],
    *,
    batch_questions: int = 1,
    max_length: int = 2048,
) -> dict:
    if batch_questions < 1:
        raise ValueError("batch_questions must be positive")
    was_training = model.training
    model.eval()
    started = time.perf_counter()
    correct = 0
    total_gold_nll = 0.0
    try:
        for start in range(0, len(examples), batch_questions):
            chunk = examples[start : start + batch_questions]
            pairs = [(example.context, choice) for example in chunk for choice in example.choices]
            scores = _score_continuations(model, pairs, max_length=max_length)
            cursor = 0
            for example in chunk:
                values = scores[cursor : cursor + len(example.choices)]
                correct += int(int(values.argmax()) == example.gold)
                total_gold_nll -= float(values[example.gold])
                cursor += len(example.choices)
    finally:
        model.train(was_training)
    return {
        "examples": len(examples),
        "accuracy": correct / len(examples),
        "mean_gold_negative_log_likelihood": total_gold_nll / len(examples),
        "elapsed_seconds": time.perf_counter() - started,
    }


def shuffled_training_batches(
    examples: list[ChoiceExample], *, microbatch_size: int, seed: int
):
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be positive")
    rng = random.Random(seed)
    while True:
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        for start in range(0, len(indices), microbatch_size):
            yield [examples[index] for index in indices[start : start + microbatch_size]]
