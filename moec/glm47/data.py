"""Local JSON/JSONL calibration loader for GLM-4.7-Flash STEP runs."""

from __future__ import annotations

import itertools
from pathlib import Path

from datasets import load_dataset
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from transformers import default_data_collator


class CachedTokenBlocks(Dataset):
    """Fixed training blocks tokenized once for all K32 configurations."""

    def __init__(self, data_file: Path, block_size: int, max_steps: int, allow_short: bool) -> None:
        tensors = load_file(str(data_file), device="cpu")
        if "input_ids" not in tensors or "labels" not in tensors:
            raise ValueError("Token cache requires input_ids and labels")
        if any(value.ndim != 2 or value.shape[1] != block_size for value in tensors.values()):
            raise ValueError("Token cache block size differs from the experiment")
        lengths = {len(value) for value in tensors.values()}
        if len(lengths) != 1 or next(iter(lengths)) < 1:
            raise ValueError("Token cache tensors have inconsistent lengths")
        total = next(iter(lengths))
        if total < max_steps and not allow_short:
            raise ValueError(f"Token cache has {total} blocks, fewer than max_steps={max_steps}")
        self.tensors = {key: value[:max_steps] for key, value in tensors.items()}
        self.length = min(total, max_steps)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {key: value[index].long() for key, value in self.tensors.items()}


def build_calibration_dataloader(
    data_file: str,
    tokenizer,
    block_size: int = 2048,
    max_steps: int = 128,
    seed: int = 42,
    batch_size: int = 1,
    num_workers: int = 2,
    allow_short: bool = False,
):
    """Build deterministic fixed-length language-modeling calibration blocks."""

    data_path = Path(data_file)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if data_path.suffix == ".safetensors":
        return DataLoader(
            CachedTokenBlocks(data_path, block_size, max_steps, allow_short),
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
            shuffle=False,
            drop_last=False,
            collate_fn=default_data_collator,
        )
    dataset = load_dataset("json", data_files={"train": str(data_path)})["train"]
    dataset = dataset.shuffle(seed=seed)
    sample_cap = min(len(dataset), max_steps * 16)
    dataset = dataset.select(range(sample_cap))

    column_names = dataset.column_names
    if "text" in column_names:
        text_field = "text"
    elif "instruction" in column_names and "output" in column_names:
        def format_instruction(batch):
            return {
                "text": [
                    f"Human: {instruction}\n\nAssistant: {output}"
                    for instruction, output in zip(batch["instruction"], batch["output"])
                ]
            }

        dataset = dataset.map(
            format_instruction,
            batched=True,
            remove_columns=column_names,
        )
        text_field = "text"
    else:
        raise ValueError(
            "Calibration JSON must contain 'text' or both 'instruction' and 'output'"
        )

    tokenized = dataset.map(
        lambda batch: tokenizer(batch[text_field], add_special_tokens=True),
        batched=True,
        remove_columns=dataset.column_names,
    )

    def group_texts(batch):
        concatenated = {
            key: list(itertools.chain.from_iterable(batch[key])) for key in batch
        }
        total_length = len(concatenated["input_ids"])
        total_length = (total_length // block_size) * block_size
        grouped = {
            key: [values[offset : offset + block_size] for offset in range(0, total_length, block_size)]
            for key, values in concatenated.items()
        }
        grouped["labels"] = [row.copy() for row in grouped["input_ids"]]
        return grouped

    blocks = tokenized.map(group_texts, batched=True)
    if len(blocks) == 0:
        raise ValueError("Calibration file produced no complete token blocks")
    if len(blocks) < max_steps and not allow_short:
        raise ValueError(
            f"Calibration file produced {len(blocks)} blocks, fewer than max_steps={max_steps}"
        )
    if len(blocks) > max_steps:
        blocks = blocks.select(range(max_steps))
    return DataLoader(
        blocks,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=False,
        drop_last=False,
        collate_fn=default_data_collator,
    )
