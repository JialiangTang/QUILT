"""Prepare the fixed evaluation sets and separate C4 partitions."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

from run import ROOT, get, put

DATA = ROOT / "data"
CACHE = ROOT / "hub"
C4 = "allenai/c4"
C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_TRAIN = "c4-train.00000-of-01024.json.gz"
C4_VALIDATION = "c4-validation.00000-of-00008.json.gz"
REVISIONS = {
    "piqa": ("ybisk/piqa", "142c51238b3ca2bc61e9a075913871b8b600e8e1", "validation", 1838),
    "boolq": ("aps/super_glue", "3de24cf8022e94f4ee4b9d55a6f539891524d646", "validation", 3270),
    "arc_challenge": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "test", 1172),
    "hellaswag": ("allenai/hellaswag", "55aa56627db098098f50549e650a00be2684f4bf", "validation", 10042),
    "wikitext2": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "test", 4358),
}


def clean_hellaswag(text):
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def item(task, row):
    if task == "piqa":
        return f"Question: {row['goal']}\nAnswer:", [row["sol1"], row["sol2"]], row["label"]
    if task == "boolq":
        prompt = f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:"
        return prompt, ["yes", "no"], 0 if row["label"] else 1
    if task == "arc_challenge":
        choices = row["choices"]
        return f"Question: {row['question']}\nAnswer:", choices["text"], choices["label"].index(row["answerKey"])
    ctx = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"
    return clean_hellaswag(ctx), [clean_hellaswag(text) for text in row["endings"]], int(row["label"])


def old_task(task):
    dest = DATA / f"{task}.json"
    if dest.is_file():
        return
    repo, revision, split, expected = REVISIONS[task]
    folder = {"boolq": "boolq/", "arc_challenge": "ARC-Challenge/", "wikitext2": "wikitext-2-raw-v1/"}.get(task)
    files = HfApi().list_repo_files(repo, revision=revision, repo_type="dataset")
    paths = sorted(p for p in files if p.endswith(".parquet") and Path(p).name.startswith(split)
                   and (folder is None or p.startswith(folder)))
    if not paths:
        paths = sorted(p for p in files if p.endswith(".parquet") and f"/{split}/" in p
                       and (folder is None or p.startswith(folder)))
    if not paths:
        raise ValueError(f"Cannot locate {task}/{split} in {repo}@{revision}")
    rows = []
    for path in paths:
        local = hf_hub_download(repo, path, revision=revision, repo_type="dataset", cache_dir=CACHE)
        rows.extend(pq.read_table(local).to_pylist())
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} {task} rows, got {len(rows)}")
    if task == "wikitext2":
        result = ["\n".join(r["text"] for r in rows)]
    else:
        result = []
        for index, row in enumerate(rows):
            prompt, candidates, gold = item(task, row)
            result.append({"id": str(index), "prompt": prompt, "choices": [" " + c for c in candidates], "gold": gold})
    put(dest, result)
    print(task, len(rows), paths, flush=True)


def c4_documents(revision, filename):
    target = ROOT / "c4_download" / revision / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        partial = target.with_suffix(".part")
        url = hf_hub_url(C4, f"en/{filename}", repo_type="dataset", revision=revision)
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "4",
             "--retry-all-errors", "--connect-timeout", "20", "--max-time", "480",
             "--output", str(partial), url],
            check=True,
        )
        subprocess.run(["gzip", "-t", str(partial)], check=True)
        partial.replace(target)
    yield from local_documents(target)


def local_documents(path):
    with gzip.open(path, "rb") as archive:
        for index, line in enumerate(archive):
            row = json.loads(line)
            if row["text"].strip():
                yield index, row["text"]


def c4_data():
    manifest = DATA / "c4_manifest.json"
    if manifest.is_file():
        return
    revision = C4_REVISION
    print(f"C4 revision {revision}", flush=True)
    from itertools import islice
    with ThreadPoolExecutor(max_workers=2) as workers:
        training = workers.submit(lambda: list(islice(c4_documents(revision, C4_TRAIN), 20000)))
        validation = workers.submit(lambda: list(c4_documents(revision, C4_VALIDATION)))
        train = training.result()
        val = validation.result()
    publish_c4(revision, train, val)


def publish_c4(revision, train, val):
    assert len(train) == 20000, f"Training shard yielded only {len(train)} documents"
    random.Random(20261102).shuffle(val)
    assert len(val) >= 3072
    files = {"c4_score": train[:1200], "c4_mean": train[1200:2400], "c4_train": train[2400:],
             "c4_monitor": val[:1024], "c4": val[1024:3072]}
    info = {"repo": C4, "revision": revision, "train_shard": C4_TRAIN, "validation_shard": C4_VALIDATION,
            "validation_seed": 20261102, "files": {}}
    for name, rows in files.items():
        path = DATA / f"{name}.json"
        put(path, [text for _, text in rows])
        info["files"][name] = {"row_ids": [index for index, _ in rows],
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    put(DATA / "c4_manifest.json", info)
    print("C4 data ready", flush=True)


def main():
    DATA.mkdir(exist_ok=True)
    with (ROOT / "prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=5) as workers:
            jobs = {task: workers.submit(old_task, task) for task in REVISIONS}
            jobs["c4"] = workers.submit(c4_data)
            errors = []
            for name, job in jobs.items():
                try:
                    job.result()
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}: {exc}")
                    print(errors[-1], flush=True)
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
