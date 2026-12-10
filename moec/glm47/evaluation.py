"""Deterministic language-model perplexity evaluation for GLM STEP variants."""

from __future__ import annotations

import math
from pathlib import Path
import time

import torch
from datasets import load_dataset
from safetensors.torch import load_file
from tqdm import tqdm


def load_evaluation_text(data_file: str | Path) -> tuple[str, int]:
    data_path = Path(data_file)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if data_path.suffix == ".parquet":
        dataset = load_dataset("parquet", data_files={"test": str(data_path)})["test"]
    else:
        dataset = load_dataset("json", data_files={"test": str(data_path)})["test"]
    if "text" not in dataset.column_names:
        raise ValueError("Evaluation data must contain a 'text' column")
    texts = [text for text in dataset["text"] if isinstance(text, str)]
    return "\n\n".join(texts), len(texts)


@torch.no_grad()
def evaluate_perplexity(
    model,
    tokenizer,
    data_file: str | Path,
    block_size: int = 2048,
    max_blocks: int = 0,
) -> dict:
    if block_size < 2:
        raise ValueError("block_size must be at least 2")
    if Path(data_file).suffix == ".safetensors":
        cached = load_file(str(data_file), device="cpu")
        input_ids = cached["input_ids"].long().reshape(1, -1)
        document_count = int(cached["document_count"].item())
    else:
        text, document_count = load_evaluation_text(data_file)
        encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded.input_ids
    total_input_tokens = int(input_ids.shape[1])
    starts = list(range(0, total_input_tokens, block_size))
    starts = [start for start in starts if total_input_tokens - start >= 2]
    if max_blocks > 0:
        starts = starts[:max_blocks]
    if not starts:
        raise ValueError("Evaluation data produced no token blocks")

    input_device = model.get_input_embeddings().weight.device
    model.eval()
    total_nll = 0.0
    predicted_tokens = 0
    block_losses: list[float] = []
    block_token_counts: list[int] = []
    started = time.perf_counter()
    for start in tqdm(starts, desc="PPL evaluation"):
        end = min(start + block_size, total_input_tokens)
        block = input_ids[:, start:end].to(input_device)
        output = model(input_ids=block, labels=block, use_cache=False, return_dict=True)
        token_count = int(block.shape[1]) - 1
        loss = float(output.loss.detach().cpu())
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite loss for block starting at token {start}: {loss}")
        total_nll += loss * token_count
        predicted_tokens += token_count
        block_losses.append(loss)
        block_token_counts.append(token_count)
        del output, block
    elapsed = time.perf_counter() - started
    mean_loss = total_nll / predicted_tokens
    return {
        "documents": document_count,
        "total_input_tokens": total_input_tokens,
        "evaluated_blocks": len(starts),
        "evaluated_predicted_tokens": predicted_tokens,
        "block_size": block_size,
        "max_blocks": max_blocks,
        "mean_loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 50.0)),
        "block_losses": block_losses,
        "block_token_counts": block_token_counts,
        "elapsed_seconds": elapsed,
        "predicted_tokens_per_second": predicted_tokens / elapsed,
    }
