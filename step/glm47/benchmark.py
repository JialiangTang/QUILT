"""lm-evaluation-harness adapter for GLM-4.7-Flash STEP overlays.

The upstream STEP repository pins lm-eval 0.3.0, whose stock Hugging Face
adapter is GPT-2-specific.  This module supplies the small compatibility
layer needed to evaluate an already-loaded GLM model (optionally with a STEP
overlay) without materialising a second model copy.
"""

from __future__ import annotations

from importlib import metadata
import fnmatch
import re
import time

import torch

from .performance import synchronize_all_cuda


DATASET_REPOSITORIES = {
    "piqa": (
        "ybisk/piqa",
        "142c51238b3ca2bc61e9a075913871b8b600e8e1",
    ),
    "ai2_arc": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
    ),
    "super_glue": (
        "aps/super_glue",
        "3de24cf8022e94f4ee4b9d55a6f539891524d646",
    ),
    "hellaswag": (
        "allenai/hellaswag",
        "55aa56627db098098f50549e650a00be2684f4bf",
    ),
    "hendrycks_test": (
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
    ),
}

CEVAL_REPOSITORY = (
    "ceval/ceval-exam",
    "617524a00b307ff6f9933702f724131fe12ca7ce",
)

GSM8K_ANSWER_RE = re.compile(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")


def _lm_eval_version() -> str:
    try:
        return metadata.version("lm-eval")
    except metadata.PackageNotFoundError:
        return "unknown"


def _expand_tasks(patterns: list[str], all_tasks: list[str]) -> list[str]:
    selected: list[str] = []
    for pattern in patterns:
        matches = fnmatch.filter(all_tasks, pattern)
        if not matches:
            raise ValueError(f"lm-eval task pattern matched nothing: {pattern}")
        for name in matches:
            if name not in selected:
                selected.append(name)
    return selected


def _build_loaded_glm_lm(
    model,
    tokenizer,
    *,
    batch_size: int,
    max_length: int,
    max_gen_toks: int,
):
    from lm_eval import base

    class LoadedGlmLM(base.BaseLM):
        def __init__(self) -> None:
            super().__init__()
            self._model = model
            self._tokenizer = tokenizer
            self._batch_size = batch_size
            self._max_length = max_length
            self._max_gen_toks = max_gen_toks
            self._device = model.get_input_embeddings().weight.device

        @property
        def eot_token_id(self):
            token_id = self._tokenizer.eos_token_id
            if token_id is None:
                token_id = self._tokenizer.bos_token_id
            if token_id is None:
                raise ValueError("Tokenizer has neither EOS nor BOS token")
            return token_id

        @property
        def max_length(self):
            return self._max_length

        @property
        def max_gen_toks(self):
            return self._max_gen_toks

        @property
        def batch_size(self):
            return self._batch_size

        @property
        def device(self):
            return self._device

        def tok_encode(self, string: str):
            return self._tokenizer.encode(string, add_special_tokens=False)

        def tok_decode(self, tokens):
            return self._tokenizer.decode(tokens, skip_special_tokens=False)

        def _model_call(self, inps):
            with torch.inference_mode():
                return self._model(input_ids=inps, use_cache=False).logits

        def _loglikelihood_tokens(self, requests, disable_tqdm=False):
            """Score only continuation positions instead of materialising full logits."""

            import torch.nn.functional as F
            from lm_eval import utils
            from tqdm import tqdm

            def collate(item):
                tokens = item[1] + item[2]
                return -len(tokens), tuple(tokens)

            reordered = utils.Reorderer(requests, collate)
            results = []
            for chunk in utils.chunks(
                tqdm(reordered.get_reordered(), disable=disable_tqdm), self.batch_size
            ):
                inputs = []
                input_lengths = []
                continuations = []
                padding_length = None
                for _, context_tokens, continuation_tokens in chunk:
                    if not context_tokens or not continuation_tokens:
                        raise ValueError("lm-eval request has empty context/continuation")
                    tokens = (context_tokens + continuation_tokens)[
                        -(self.max_length + 1) :
                    ][:-1]
                    input_tensor = torch.tensor(tokens, dtype=torch.long, device=self.device)
                    input_length = input_tensor.shape[0]
                    if padding_length is None:
                        padding_length = input_length
                    input_tensor = F.pad(input_tensor, (0, padding_length - input_length))
                    inputs.append(input_tensor.unsqueeze(0))
                    input_lengths.append(input_length)
                    continuations.append(continuation_tokens)
                batched_inputs = torch.cat(inputs, dim=0)
                with torch.inference_mode():
                    hidden = self._model.model(
                        input_ids=batched_inputs,
                        use_cache=False,
                        return_dict=True,
                    ).last_hidden_state
                for row, ((cache_key, _, _), input_length, continuation_tokens) in enumerate(
                    zip(chunk, input_lengths, continuations)
                ):
                    continuation_length = len(continuation_tokens)
                    selected_hidden = hidden[
                        row,
                        input_length - continuation_length : input_length,
                    ]
                    with torch.inference_mode():
                        logits = self._model.lm_head(selected_hidden).float()
                        log_probs = F.log_softmax(logits, dim=-1)
                    targets = torch.tensor(
                        continuation_tokens, dtype=torch.long, device=log_probs.device
                    )
                    greedy = bool((log_probs.argmax(dim=-1) == targets).all().item())
                    score = float(
                        log_probs.gather(1, targets.unsqueeze(-1)).sum().item()
                    )
                    answer = (score, greedy)
                    if cache_key is not None:
                        self.cache_hook.add_partial("loglikelihood", cache_key, answer)
                    results.append(answer)
                del hidden, batched_inputs
            return reordered.get_original(results)

        def _model_generate(self, context, max_length, eos_token_id):
            pad_token_id = self._tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.eot_token_id
            with torch.inference_mode():
                return self._model.generate(
                    context,
                    max_length=max_length,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=False,
                    use_cache=True,
                )

    return LoadedGlmLM()


def evaluate_lm_harness(
    model,
    tokenizer,
    task_patterns: list[str],
    *,
    batch_size: int = 1,
    max_length: int = 2048,
    max_gen_toks: int = 256,
    num_fewshot: int = 0,
    limit: int | None = None,
) -> dict:
    """Run lm-eval 0.3.0 tasks on an already loaded base/overlay model."""

    import datasets
    from lm_eval import evaluator, tasks

    selected_tasks = _expand_tasks(task_patterns, list(tasks.ALL_TASKS))
    started = time.perf_counter()
    original_load_dataset = datasets.load_dataset

    def load_pinned_dataset(path, *args, **kwargs):
        if path in DATASET_REPOSITORIES:
            path, revision = DATASET_REPOSITORIES[path]
            kwargs.setdefault("revision", revision)
        return original_load_dataset(path, *args, **kwargs)

    datasets.load_dataset = load_pinned_dataset
    try:
        raw = evaluator.simple_evaluate(
            model=_build_loaded_glm_lm(
                model,
                tokenizer,
                batch_size=batch_size,
                max_length=max_length,
                max_gen_toks=max_gen_toks,
            ),
            tasks=selected_tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            device=str(model.get_input_embeddings().weight.device),
            no_cache=True,
            limit=limit,
            bootstrap_iters=0,
            check_integrity=False,
        )
    finally:
        datasets.load_dataset = original_load_dataset
    elapsed = time.perf_counter() - started
    raw["config"]["model"] = "loaded-glm47-step-overlay"
    mmlu_scores = [
        metrics["acc"]
        for name, metrics in raw.get("results", {}).items()
        if name.startswith("hendrycksTest-") and "acc" in metrics
    ]
    summary = {
        "task_patterns": task_patterns,
        "expanded_tasks": selected_tasks,
        "task_count": len(selected_tasks),
        "elapsed_seconds": elapsed,
        "mmlu_macro_accuracy": (
            sum(mmlu_scores) / len(mmlu_scores) if mmlu_scores else None
        ),
    }
    return {
        "protocol": {
            "harness": "lm-evaluation-harness",
            "harness_version": _lm_eval_version(),
            "num_fewshot": num_fewshot,
            "batch_size": batch_size,
            "max_length": max_length,
            "max_generation_tokens": max_gen_toks,
            "thinking": False,
            "chat_template": False,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "limit": limit,
            "dataset_repositories": {
                alias: {"repo_id": repo_id, "revision": revision}
                for alias, (repo_id, revision) in DATASET_REPOSITORIES.items()
            },
        },
        "summary": summary,
        "results": raw,
    }


def _ceval_question(doc: dict, answer: str | None = None) -> str:
    text = (
        f"{doc['question']}\n"
        f"A. {doc['A']}\n"
        f"B. {doc['B']}\n"
        f"C. {doc['C']}\n"
        f"D. {doc['D']}\n"
        "答案："
    )
    return text + (answer if answer is not None else "")


def evaluate_ceval(
    model,
    tokenizer,
    *,
    batch_size: int = 16,
    max_length: int = 2048,
    num_fewshot: int = 5,
    limit_per_subject: int | None = None,
) -> dict:
    """Evaluate all C-Eval subjects by option conditional log-likelihood."""

    import datasets

    repo_id, revision = CEVAL_REPOSITORY
    subjects = datasets.get_dataset_config_names(repo_id, revision=revision)
    lm = _build_loaded_glm_lm(
        model,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        max_gen_toks=1,
    )
    header = "以下是中国考试中的单项选择题，请选出正确答案。\n\n"
    labels = ["A", "B", "C", "D"]
    requests: list[tuple[str, str]] = []
    examples: list[tuple[str, str]] = []
    subject_counts: dict[str, int] = {}
    started = time.perf_counter()
    for subject in subjects:
        dataset = datasets.load_dataset(repo_id, subject, revision=revision)
        dev_docs = list(dataset["dev"])
        eval_docs = list(dataset["test"])
        if limit_per_subject is not None:
            eval_docs = eval_docs[:limit_per_subject]
        prefix = header
        for doc in dev_docs[:num_fewshot]:
            prefix += _ceval_question(doc, str(doc["answer"])) + "\n\n"
        subject_counts[subject] = len(eval_docs)
        for doc in eval_docs:
            context = prefix + _ceval_question(doc)
            gold = str(doc["answer"])
            examples.append((subject, gold))
            for label in labels:
                requests.append((context, label))
    scores = lm.loglikelihood(requests)
    by_subject = {
        subject: {"correct": 0, "total": count}
        for subject, count in subject_counts.items()
    }
    total_correct = 0
    for idx, (subject, gold) in enumerate(examples):
        option_scores = [scores[idx * 4 + j][0] for j in range(4)]
        prediction = labels[max(range(4), key=option_scores.__getitem__)]
        if prediction == gold:
            total_correct += 1
            by_subject[subject]["correct"] += 1
    for metrics in by_subject.values():
        metrics["accuracy"] = (
            metrics["correct"] / metrics["total"] if metrics["total"] else None
        )
    total = len(examples)
    macro_scores = [
        metrics["accuracy"]
        for metrics in by_subject.values()
        if metrics["accuracy"] is not None
    ]
    return {
        "protocol": {
            "dataset": repo_id,
            "revision": revision,
            "split": "test",
            "subjects": len(subjects),
            "num_fewshot": num_fewshot,
            "scoring": "conditional_loglikelihood_A_B_C_D",
            "batch_size": batch_size,
            "max_length": max_length,
            "thinking": False,
            "chat_template": False,
            "limit_per_subject": limit_per_subject,
        },
        "metrics": {
            "correct": total_correct,
            "total": total,
            "micro_accuracy": total_correct / total if total else None,
            "macro_accuracy": sum(macro_scores) / len(macro_scores),
            "elapsed_seconds": time.perf_counter() - started,
        },
        "subjects": by_subject,
    }


def _extract_gsm8k_answer(text: str) -> str | None:
    matches = GSM8K_ANSWER_RE.findall(text)
    return matches[-1].replace(",", "") if matches else None


def _generated_token_count(
    token_ids: torch.Tensor,
    *,
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> int:
    """Count a generated continuation through its first EOS/padding token."""

    count = 0
    for token_id in token_ids.tolist():
        count += 1
        if eos_token_id is not None and token_id == eos_token_id:
            break
        if pad_token_id is not None and token_id == pad_token_id:
            break
    return count


def evaluate_gsm8k(
    model,
    tokenizer,
    *,
    batch_size: int = 4,
    max_length: int = 2048,
    max_new_tokens: int = 256,
    num_fewshot: int = 5,
    limit: int | None = None,
) -> dict:
    """Run a fixed few-shot, greedy GSM8K generation protocol."""

    import datasets
    from tqdm import tqdm

    repo_id, revision = DATASET_REPOSITORIES["gsm8k"]
    dataset = datasets.load_dataset(repo_id, "main", revision=revision)
    fewshot = list(dataset["train"])[:num_fewshot]
    eval_docs = list(dataset["test"])
    if limit is not None:
        eval_docs = eval_docs[:limit]
    instruction = (
        "Solve each grade-school math problem. Show the reasoning, then end the "
        "answer with exactly '#### ' followed by the numeric answer.\n\n"
    )
    prefix = instruction
    for doc in fewshot:
        prefix += f"Question: {doc['question']}\nAnswer: {doc['answer']}\n\n"
    prompts = [prefix + f"Question: {doc['question']}\nAnswer:" for doc in eval_docs]
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    input_device = model.get_input_embeddings().weight.device
    generations: list[str] = []
    total_input_tokens = 0
    total_generated_tokens = 0
    generation_seconds = 0.0
    batch_timings = []
    started = time.perf_counter()
    try:
        for start in tqdm(range(0, len(prompts), batch_size), desc="GSM8K generation"):
            batch_prompts = prompts[start : start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).to(input_device)
            input_length = encoded.input_ids.shape[1]
            batch_input_tokens = int(encoded.attention_mask.sum().item())
            synchronize_all_cuda()
            batch_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            synchronize_all_cuda()
            batch_seconds = time.perf_counter() - batch_started
            continuation_ids = output[:, input_length:]
            batch_generated_tokens = sum(
                _generated_token_count(
                    row,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row in continuation_ids
            )
            total_input_tokens += batch_input_tokens
            total_generated_tokens += batch_generated_tokens
            generation_seconds += batch_seconds
            batch_timings.append(
                {
                    "batch_index": len(batch_timings),
                    "batch_size": len(batch_prompts),
                    "input_tokens": batch_input_tokens,
                    "generated_tokens": batch_generated_tokens,
                    "generation_seconds": batch_seconds,
                    "generated_tokens_per_second_global": (
                        batch_generated_tokens / batch_seconds
                    ),
                }
            )
            generations.extend(
                tokenizer.batch_decode(
                    continuation_ids, skip_special_tokens=True
                )
            )
    finally:
        tokenizer.padding_side = original_padding_side
    correct = 0
    invalid = 0
    examples = []
    for doc, generation in zip(eval_docs, generations):
        prediction = _extract_gsm8k_answer(generation)
        gold = _extract_gsm8k_answer(str(doc["answer"]))
        is_correct = prediction is not None and prediction == gold
        correct += int(is_correct)
        invalid += int(prediction is None)
        examples.append(
            {
                "question": doc["question"],
                "gold": gold,
                "prediction": prediction,
                "correct": is_correct,
                "generation": generation,
            }
        )
    total = len(eval_docs)
    return {
        "protocol": {
            "dataset": repo_id,
            "revision": revision,
            "split": "test",
            "num_fewshot": num_fewshot,
            "fewshot_selection": "first_n_train_rows",
            "prompt": instruction,
            "answer_regex": GSM8K_ANSWER_RE.pattern,
            "batch_size": batch_size,
            "max_length": max_length,
            "max_new_tokens": max_new_tokens,
            "thinking": False,
            "chat_template": False,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "limit": limit,
        },
        "metrics": {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else None,
            "invalid_answers": invalid,
            "elapsed_seconds": time.perf_counter() - started,
            "generation_seconds": generation_seconds,
            "input_tokens": total_input_tokens,
            "generated_tokens": total_generated_tokens,
            "generated_tokens_per_second_global": (
                total_generated_tokens / generation_seconds
                if generation_seconds
                else None
            ),
            "input_plus_generated_tokens_per_second_global": (
                (total_input_tokens + total_generated_tokens) / generation_seconds
                if generation_seconds
                else None
            ),
        },
        "batch_timings": batch_timings,
        "examples": examples,
    }
