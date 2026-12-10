"""Evaluation helpers and a resumable single-GPU job queue."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
REPORT = ROOT / "report.md"
CONFIG_FILE = Path(os.environ.get("MOEC_CONFIG", REPO / "config.json"))
CONFIG = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.is_file() else {}


def setting(name, default=None):
    return os.environ.get(f"MOEC_{name.upper()}", CONFIG.get(name, default))


def required_path(name):
    defaults = {
        "ceval_dir": ROOT / "datasets/ceval",
        "mmlu_dir": ROOT / "datasets/mmlu/all",
    }
    value = setting(name, defaults.get(name))
    if not value:
        raise RuntimeError(f"Set {name!r} in config.json or MOEC_{name.upper()} in the environment")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO / path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


PYTHON = setting("glm_python", sys.executable)
MOON_PYTHON = setting("moon_python", PYTHON)
EXTRAS = setting("extra_pythonpath")
TASKS = ("c4", "wikitext2", "piqa", "boolq", "arc_challenge", "hellaswag", "ceval", "mmlu")


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def get(path, default=None):
    if path.is_file():
        return json.loads(path.read_text())
    return default


def group(model, k, arm):
    return f"{model}_k{k}_{arm}" if k else f"{model}_{arm}"


def read_trace(path):
    if not path.is_file():
        return {}
    raw = path.read_bytes()
    last_complete = raw.rfind(b"\n") + 1
    if last_complete < len(raw):
        with path.open("r+b") as handle:
            handle.truncate(last_complete)
    return {item["id"]: item for item in map(json.loads, raw[:last_complete].splitlines())}


def all_groups():
    for model in ("glm", "moon"):
        yield model, 0, "original"
        for k in (24, 32):
            arms = ("man", "reap", "mean", "full", "direct", "grouped", "observable",
                    "classical", "random") if model == "glm" else ("step", "reap", "man", "mean", "full")
            for arm in arms:
                yield model, k, arm
                if model == "glm" and arm in {"full", "direct", "grouped", "observable"}:
                    yield model, k, arm + "_frozen"


def refresh_report(state):
    """Summarize task metrics from the repository's result directory."""
    plan = get(ROOT / "queue.json", {"jobs": []})["jobs"]
    scheduled = {job["name"]: job for job in plan}
    lines = [
        "# Experiment progress", "",
        f"Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC.", "",
        "Avg6 is the unweighted mean of PIQA, BoolQ, ARC-Challenge, HellaSwag, C-Eval, and MMLU.", "",
        "| Model | K | Method | Status | C4 PPL | WikiText-2 PPL | PIQA | BoolQ | ARC-C | HellaSwag | C-Eval | MMLU | Avg6 |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, keep, arm in all_groups():
        name = group(model, keep, arm)
        result_dir = ROOT / "results" / name
        scores = []
        for task in TASKS:
            result = get(result_dir / f"{task}.json", {})
            key = "perplexity" if task in TASKS[:2] else "accuracy"
            scores.append(result.get(key))
        avg = sum(scores[2:]) / 6 if all(s is not None for s in scores[2:]) else None
        jobs = [value for value in state.values() if value.get("result") == name]
        if all(score is not None for score in scores):
            status = "complete"
        elif any(job.get("status") == "运行中" for job in jobs):
            status = "running"
        elif any(job.get("status") == "失败" for job in jobs):
            status = "failed"
        else:
            status = "pending"
        values = ["—" if value is None else f"{value:.3f}" if index < 2 else f"{value:.2%}"
                  for index, value in enumerate([*scores, avg])]
        lines.append("| " + " | ".join([model.upper(), str(keep or 64), arm, status, *values]) + " |")
    lines.extend(["", "## Jobs", "", "| Job | Status | GPU | Log |",
                  "| --- | --- | --- | --- |"])
    for name in scheduled:
        record = state.get(name, {})
        lines.append("| " + " | ".join([
            f"`{name}`", record.get("status", "pending"),
            str(record.get("gpu", "—")), f"`{record.get('log', '—')}`",
        ]) + " |")
    temp = REPORT.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(REPORT)


def load_tokenizer(model_name):
    from transformers import AutoTokenizer

    if model_name == "glm":
        return AutoTokenizer.from_pretrained(required_path("glm_model"), local_files_only=True, use_fast=True)
    # Seed the official tiktoken cache from the local model file.
    moon_model = required_path("moon_model")
    vocab = moon_model / "tiktoken.model"
    cache = ROOT / "tiktoken_cache"
    cache.mkdir(exist_ok=True)
    target = cache / hashlib.sha1(str(vocab).encode()).hexdigest()
    if not target.is_file():
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(vocab.read_bytes())
        temp.replace(target)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    return AutoTokenizer.from_pretrained(moon_model, trust_remote_code=True, local_files_only=True, use_fast=False)


def load_model(model_name, checkpoint=None):
    import torch
    from transformers import AutoModelForCausalLM

    tokenizer = load_tokenizer(model_name)
    if model_name == "glm":
        sys.path.insert(0, str(REPO))
        from moec.glm47.cli import load_model as load_glm
        from moec.glm47.checkpoint import load_step_overlay

        model = load_glm(str(required_path("glm_model")), attention_backend="sdpa")
        if checkpoint:
            load_step_overlay(model, checkpoint)
    else:
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import modeling_utils

        moon_model = required_path("moon_model")
        original_load_state_dict = modeling_utils.load_state_dict

        def load_moon_shard(checkpoint_file, *args, **kwargs):
            file = Path(checkpoint_file)
            if file.parent.resolve() == moon_model.resolve() and file.suffix == ".safetensors":
                with safe_open(file, framework="pt") as shard:
                    missing_format_metadata = shard.metadata() is None
                if missing_format_metadata:
                    return load_file(file)
            return original_load_state_dict(checkpoint_file, *args, **kwargs)

        modeling_utils.load_state_dict = load_moon_shard
        try:
            model = AutoModelForCausalLM.from_pretrained(
                moon_model, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True, device_map={"": 0}, attn_implementation="eager",
            )
        finally:
            modeling_utils.load_state_dict = original_load_state_dict
    return model.eval(), tokenizer


def collect_questions():
    import pyarrow.parquet as pq

    prepared = ROOT / "data"
    prepared.mkdir(exist_ok=True)
    ceval_dir = required_path("ceval_dir")
    mmlu_dir = required_path("mmlu_dir")
    letters = "ABCD"
    ceval = []
    for path in sorted(ceval_dir.glob("*/val-*.parquet")):
        subject = path.parent.name
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            choices = "\n".join(f"{letter}. {row[letter]}" for letter in letters)
            prompt = f"以下是一道单项选择题。请从 A、B、C、D 中选择正确答案。\n\n{row['question']}\n{choices}\n答案："
            ceval.append({"id": f"{subject}:{row.get('id', i)}", "subject": subject,
                          "prompt": prompt, "gold": letters.index(row["answer"])})

    def mmlu_prompt(row):
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, row["choices"]))
        return f"{row['question']}\n{options}\nAnswer:"

    dev = defaultdict(list)
    for row in pq.read_table(mmlu_dir / "dev-00000-of-00001.parquet").to_pylist():
        dev[row["subject"]].append(row)
    mmlu = []
    for i, row in enumerate(pq.read_table(mmlu_dir / "test-00000-of-00001.parquet").to_pylist()):
        subject = row["subject"]
        assert len(dev[subject]) >= 5
        prefix = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        prefix += "".join(mmlu_prompt(example) + f" {letters[example['answer']]}\n\n"
                          for example in dev[subject][:5])
        mmlu.append({"id": str(i), "subject": subject, "prompt": prefix + mmlu_prompt(row),
                     "gold": row["answer"]})
    assert len(ceval) == 1346 and len({row["subject"] for row in ceval}) == 52
    assert len(mmlu) == 14042 and len(dev) == 57
    put(prepared / "ceval.json", ceval)
    put(prepared / "mmlu.json", mmlu)


def encode_advanced(tokenizer, rows, task, model_name):
    encode_cache = ROOT / "data" / f"{model_name}_{task}_encoded.json"

    def render(row):
        prompt = row["prompt"]
        if model_name == "moon" and task == "ceval":
            instruction, answer = prompt.rsplit("\n", 1)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True
            ) + answer
        return prompt

    cached = get(encode_cache)
    if cached is None:
        prompts = [render(row) for row in rows]
        suffix = "答案：" if task == "ceval" else "Answer:"
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        suffix_ids = encode(suffix)
        suffix_candidates = []
        for letter in "ABCD":
            for answer in (" " + letter, letter):
                full = encode(suffix + answer)
                if len(full) == len(suffix_ids) + 1 and full[:-1] == suffix_ids:
                    suffix_candidates.append((answer, full[-1]))
                    break
        assert len(suffix_candidates) == 4 and len({token for _, token in suffix_candidates}) == 4
        cached = []
        for i, prompt in enumerate(prompts):
            ids = encode(prompt)
            if not prompt.endswith(suffix):
                raise ValueError(f"Unexpected answer prompt in {task}/{rows[i]['id']}")
            if i % 97 == 0:
                for answer, token in suffix_candidates:
                    if encode(prompt + answer) != ids + [token]:
                        raise ValueError(f"Unaligned answer token in {task}/{rows[i]['id']}")
            cached.append((ids, [token for _, token in suffix_candidates]))
        put(encode_cache, cached)
    return [(row, *item) for row, item in zip(rows, cached, strict=True)]


def score_choices(model, tokenizer, rows, destination, task, model_name):
    import torch

    device = model.get_input_embeddings().weight.device
    params = inspect.signature(model.forward).parameters
    output_options = {"logits_to_keep": 1} if "logits_to_keep" in params else {}
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise RuntimeError("Missing padding token")
    trace = destination / f"{task}.jsonl"
    previous = read_trace(trace)
    put(destination / "progress.json", {"message": f"{task} 准备输入（已有 {len(previous)}/{len(rows)} 题）"})
    encoded = encode_advanced(tokenizer, rows, task, model_name)
    single_batch = 8 if model_name == "moon" else 16
    progress_file = destination / "progress.json"
    queue = sorted((x for x in encoded if x[0]["id"] not in previous), key=lambda x: len(x[1]))

    @torch.inference_mode()
    def score(batch):
        width = max(len(item[1]) for item in batch)
        pad_widths = [width - len(item[1]) for item in batch]
        input_ids = torch.tensor([[pad] * n + item[1] for n, item in zip(pad_widths, batch)], device=device)
        mask = torch.tensor([[0] * n + [1] * len(item[1]) for n, item in zip(pad_widths, batch)], device=device)
        position_ids = (mask.cumsum(dim=1) - 1).clamp_min(0)
        token_ids = torch.tensor([item[2] for item in batch], device=device)
        if model_name == "moon" and not output_options:
            hidden = model.model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                                 use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[:, -1])
        else:
            logits = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                           use_cache=False, **output_options).logits[:, -1]
        return logits.gather(1, token_ids).float().cpu().tolist()

    with trace.open("a", encoding="utf-8") as handle:
        offset = 0
        while offset < len(queue):
            batch = queue[offset:offset + single_batch]
            try:
                scores = score(batch)
            except torch.OutOfMemoryError:
                if single_batch == 1:
                    raise
                single_batch //= 2
                torch.cuda.empty_cache()
                continue
            for item, values in zip(batch, scores):
                row, _, candidates = item
                highest, runner_up, *_ = sorted(values, reverse=True)
                retry = highest - runner_up <= 2.0 and len(batch) > 1
                if retry:
                    values = score([item])[0]
                pred = max(range(4), key=values.__getitem__)
                record = {"id": row["id"], "subject": row["subject"], "gold": row["gold"],
                          "pred": pred, "correct": pred == row["gold"], "answer_token_ids": candidates,
                          "scores": values, "single_recompute": retry}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                previous[record["id"]] = record
            handle.flush()
            offset += len(batch)
            put(progress_file, {"message": f"{task} {len(previous)}/{len(rows)}"})
    assert len(previous) == len(rows)
    subjects = defaultdict(list)
    for record in previous.values():
        subjects[record["subject"]].append(record["correct"])
    return {"accuracy": sum(item["correct"] for item in previous.values()) / len(rows),
            "questions": len(rows), "subjects": {s: sum(v) / len(v) for s, v in subjects.items()},
            "single_recomputes": sum(item["single_recompute"] for item in previous.values())}



def supervisor():
    import torch

    lock = (ROOT / "supervisor.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    pool = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
    if len(pool) != torch.cuda.device_count() or not pool:
        raise RuntimeError(f"CUDA visibility and device count disagree: {visible!r}")
    print(f"CUDA cards available to this process: {pool}", flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    state_file = ROOT / "state.json"
    state = get(state_file, {})
    workers = {}
    jobs = {job["name"]: job for job in get(ROOT / "queue.json", {"jobs": []})["jobs"]}
    for name, value in state.items():
        if value["status"] != "运行中":
            continue
        job = jobs.get(name)
        if job and running_job(value.get("pid", 0), job["command"]):
            workers[value["gpu"]] = name, AdoptedWorker(value["pid"], job)
        else:
            value["status"] = "中断，等待继续"
    while True:
        for card, (job, process) in tuple(workers.items()):
            code = process.poll()
            if code is not None:
                state[job]["status"] = "完成" if code == 0 else "失败"
                state[job]["exit_code"] = code
                del workers[card]
        config = get(ROOT / "queue.json", {"jobs": []})
        for job in config["jobs"]:
            name = job["name"]
            state.setdefault(name, {"status": "排队", "stage": job["stage"], "result": job["result"]})
            if state[name]["status"] not in {"排队", "中断，等待继续"}:
                continue
            if not all(state.get(d, {}).get("status") == "完成" for d in job.get("after", [])):
                continue
            if not all((ROOT / file).is_file() for file in job.get("requires", [])):
                continue
            available = [card for card in pool if card not in workers]
            if not available:
                continue
            card = available[0]
            python_paths = [str(REPO)]
            if EXTRAS:
                python_paths.append(EXTRAS)
            if os.environ.get("PYTHONPATH"):
                python_paths.append(os.environ["PYTHONPATH"])
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=card, TOKENIZERS_PARALLELISM="false",
                               PYTHONPATH=os.pathsep.join(python_paths), HF_MODULES_CACHE=str(ROOT / "hf_modules"),
                               OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
            log = ROOT / "logs" / f"{name}.log"
            with log.open("ab") as handle:
                python = job.get("python") or (MOON_PYTHON if name.startswith("moon") else PYTHON)
                proc = subprocess.Popen([python, "-B", *job["command"]],
                                        cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT)
            state[name].update(status="运行中", gpu=card, pid=proc.pid, log=f"logs/{log.name}")
            workers[card] = name, proc
        put(state_file, state)
        refresh_report(state)
        if not workers and config.get("finished") and all(
            state[j["name"]]["status"] in {"完成", "失败"} for j in config["jobs"]
        ):
            break
        time.sleep(10)


def running_job(pid, command):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return all(arg.encode() in args for arg in command)
    except FileNotFoundError:
        return False


class AdoptedWorker:
    def __init__(self, pid, job):
        self.pid = pid
        self.job = job

    def poll(self):
        if running_job(self.pid, self.job["command"]):
            return None
        return 0 if all((ROOT / p).is_file() for p in self.job["produces"]) else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("questions", "supervise", "launch", "report"))
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.action == "questions":
        collect_questions()
    elif args.action == "report":
        refresh_report(get(ROOT / "state.json", {}))
    elif args.action == "supervise":
        supervisor()
    else:
        (ROOT / "logs").mkdir(exist_ok=True)
        command = ["prepare.py"] if args.prepare else [__file__, "supervise"]
        log_name = "prepare.log" if args.prepare else "supervisor.log"
        with (ROOT / "logs" / log_name).open("ab") as log:
            process = subprocess.Popen([sys.executable, "-B", *command], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"{log_name} PID {process.pid}", flush=True)


if __name__ == "__main__":
    main()
