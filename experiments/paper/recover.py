"""Calibrate, train, and evaluate one fixed K24/K32 experiment arm."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from run import REPO, ROOT, TASKS, get, group, load_model, put, read_trace, required_path, score_choices

sys.path.insert(0, str(REPO))
from moec.quantum.structured import StructuredBiasGenerator  # noqa: E402
from moec.glm47.replacement.structured_quantum import StructuredStepPrunedExperts  # noqa: E402
from moec.glm47.multiple_choice_recovery import _score_continuations  # noqa: E402

DATA = ROOT / "data"
class FrozenRandomReadout(nn.Module):
    def __init__(self, reference, seed):
        super().__init__()
        rng = torch.Generator(device="cpu").manual_seed(seed)
        latent = torch.randn(32, generator=rng)
        matrix = torch.randn(reference.numel(), 32, generator=rng) / math.sqrt(32)
        target = float(reference.detach().square().mean().sqrt())
        initial = matrix @ latent
        lower, upper = 0., 1.
        while float(torch.tanh(initial * upper).square().mean().sqrt()) < target:
            upper *= 2
            if upper > 1e6:
                raise RuntimeError("Unable to match the initial PQC readout scale")
        for _ in range(32):
            scale = (lower + upper) * 0.5
            if float(torch.tanh(initial * scale).square().mean().sqrt()) < target:
                lower = scale
            else:
                upper = scale
        self.register_buffer("matrix", matrix.to(reference.device))
        self.latent = nn.Parameter((latent * scale).to(reference.device))

    def forward(self):
        return torch.tanh(self.matrix @ self.latent)


class MatchedGenerator(StructuredBiasGenerator):
    def __init__(self, means, layer, arm):
        group_ids = None
        if arm == "random":
            count = means.shape[0]
            assert count % 4 == 0
            rng = torch.Generator(device="cpu").manual_seed(29011 + layer)
            ids = torch.randperm(count, generator=rng)
            group_ids = torch.empty_like(ids)
            group_ids[ids] = torch.arange(4).repeat_interleave(count // 4)
        super().__init__(means, mode="observable_pqc", num_qubits=8, depth=2,
                         seed=42 + layer, num_groups=4, grouping="balanced_mean_cosine", pauli_max_weight=3,
                         pauli_weight_rule="at_most", encoder_hidden=32,
                         coefficient_rank=16, ansatz="ry_rz_cnot", group_ids=group_ids)
        if arm == "classical":
            with torch.no_grad():
                reference = self.observables(self.circuit.statevector()[0])
                self.classical = FrozenRandomReadout(reference, 14171 + layer)
                del self.circuit
                self.initial_projection.copy_(self.projection(self.readout(means), self.group_ids))

    def readout(self, means):
        if not hasattr(self, "classical"):
            return super().readout(means)
        coefficients = self.encoder(means.float() / self.input_scale)
        return torch.einsum("nqp,p->nq", coefficients, self.classical())


def atomic_save(value, path):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value, temp)
    temp.replace(path)


def tokens(tokenizer, name, limit=None):
    path = DATA / f"{name}.json"
    texts = get(path)
    if texts is None:
        raise FileNotFoundError(path)
    ids = tokenizer.encode("\n\n".join(texts), add_special_tokens=False)
    if limit:
        needed = 2048 * limit
        if len(ids) < needed:
            raise ValueError(f"{name} contains {len(ids)} tokens, expected at least {needed}")
        return torch.tensor(ids[:needed], dtype=torch.long).view(-1, 2048)
    return [block for block in torch.tensor(ids, dtype=torch.long).split(2048) if len(block) > 1]


def setup_model(model, name, keep, arm, router_update=True):
    if name == "moon" and arm in {"grouped", "observable"}:
        raise ValueError(f"{arm} is a GLM-only ablation")
    if name == "glm":
        from moec.glm47.paper import replace

        table = torch.load(DATA / "glm_calibration.pt", map_location="cpu", weights_only=True)
        layers = replace(model, table, keep, arm)
    else:
        from moec.moonlight.paper import moe_layers, replace

        table = torch.load(DATA / "moon_calibration.pt", map_location="cpu", weights_only=True)
        replace(model, table, keep, arm)
        layers = {i: layer.mlp for i, layer in moe_layers(model).items()}
    model.requires_grad_(False)
    for index, layer in layers.items():
        experts = layer.experts if name == "glm" else layer
        if arm not in {"full", "classical", "random", "grouped", "observable", "direct", "step"}:
            continue
        if arm in {"direct", "step"}:
            experts.pruned_bias.requires_grad_(True)
        else:
            if name == "glm":
                if arm == "grouped":
                    mode, groups, ansatz = "grouped_pqc", 4, "rx_rz_cz"
                elif arm == "observable":
                    mode, groups, ansatz = "observable_pqc", None, "ry_rz_cz"
                else:
                    mode, groups, ansatz = "observable_pqc", 4, "ry_rz_cnot"
                experts = StructuredStepPrunedExperts.from_step_module(
                    experts, mode=mode, num_qubits=8, depth=2, seed=42 + index,
                    num_groups=groups, ansatz=ansatz,
                )
                layer.experts = experts
            means = experts.pruned_bias.detach().float().index_select(0, experts.pruned_ids)
            if name != "glm" or arm in {"classical", "random"}:
                experts.bias_generator = MatchedGenerator(means, index, arm)
            experts.bias_generator.requires_grad_(True)
            assert torch.equal(experts.current_bias_table().detach(), experts.pruned_bias.detach())
        if name == "moon":
            layer.gate.weight = nn.Parameter(layer.gate.weight.detach().float())
        layer.gate.requires_grad_(router_update)
    return layers


@torch.inference_mode()
def export_lookup(model, tokenizer, name, layers, dest):
    ids = tokenizer.encode("A short routing check.", add_special_tokens=False)
    input_ids = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
    reference = model(input_ids=input_ids, use_cache=False).logits
    export = {}
    for index, layer in layers.items():
        module = layer.experts if name == "glm" else layer
        table = module.current_bias_table()
        if table is None:
            continue
        exported = {
            "bias": table.cpu(),
            "router": {k: v.cpu() for k, v in layer.gate.state_dict().items()},
            "keep_ids": sorted(layer.kept) if name == "moon" else module.keep_ids.cpu(),
        }
        if getattr(module, "bias_generator", None) is not None:
            exported["groups"] = module.bias_generator.group_ids.cpu()
        export[index] = exported
    file = dest / "bias_lookup.pt"
    atomic_save(export, file)
    restored = torch.load(file, map_location="cpu", weights_only=True)
    for index, record in restored.items():
        layer = layers[index]
        module = layer.experts if name == "glm" else layer
        layer.gate.load_state_dict(record["router"])
        lookup = record["bias"].to(module.pruned_bias.device)
        module.current_bias_table = lambda value=lookup: value
    actual = model(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(reference, actual, rtol=0, atol=0)
    put(dest / "export_check.json", {"max_logits_error": float((actual - reference).abs().max())})


def lm_loss(model, input_ids, training):
    hidden = model.model(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state
    states = hidden[:, :-1].flatten(0, 1)
    truth = input_ids[:, 1:].flatten()

    def loss_chunk(values, targets):
        return F.cross_entropy(model.lm_head(values).float(), targets, reduction="sum")

    parts = []
    for x, y in zip(states.split(256), truth.split(256)):
        if training:
            parts.append(checkpoint(loss_chunk, x, y, use_reentrant=False))
        else:
            parts.append(loss_chunk(x, y))
    return torch.stack(parts).sum() / truth.numel()


@torch.inference_mode()
def perplexity(model, blocks, progress=None):
    device = model.get_input_embeddings().weight.device
    total, count = 0., 0
    losses = []
    for i, block in enumerate(blocks, 1):
        loss = float(lm_loss(model, block[None].to(device), False))
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite loss on block {i}")
        predicted = len(block) - 1
        total += loss * predicted
        count += predicted
        losses.append(loss)
        if progress and i % 8 == 0:
            progress(i, len(blocks))
    return {"perplexity": math.exp(total / count), "mean_loss": total / count,
            "predicted_tokens": count, "block_losses": losses}


@torch.inference_mode()
def evaluate_continuations(model, tokenizer, rows, dest, task, progress):
    encode = lambda text: tuple(tokenizer.encode(text, add_special_tokens=False))
    examples = [(row, encode(row["prompt"]), [encode(c) for c in row["choices"]]) for row in rows]
    trace = dest / f"{task}.jsonl"
    import json

    previous = read_trace(trace)
    examples = sorted((x for x in examples if x[0]["id"] not in previous),
                      key=lambda x: len(x[1]) + max(map(len, x[2])))
    cursor, batch_size = 0, 8
    with trace.open("a", encoding="utf-8") as handle:
        while cursor < len(examples):
            batch = examples[cursor:cursor + batch_size]
            pairs = [(context, choice) for _, context, candidates in batch for choice in candidates]
            try:
                scores = _score_continuations(model, pairs, max_length=2048).cpu().tolist()
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                continue
            offset = 0
            for row, _, candidates in batch:
                values = scores[offset:offset + len(candidates)]
                offset += len(candidates)
                pred = max(range(len(values)), key=values.__getitem__)
                record = {"id": row["id"], "gold": row["gold"], "pred": pred,
                          "correct": pred == row["gold"], "scores": values}
                previous[row["id"]] = record
                handle.write(json.dumps(record) + "\n")
            cursor += len(batch)
            handle.flush()
            progress(len(previous), len(rows))
    return {"accuracy": sum(r["correct"] for r in previous.values()) / len(rows),
            "mean_gold_negative_log_likelihood":
                -sum(r["scores"][r["gold"]] for r in previous.values()) / len(rows),
            "questions": len(rows)}


def evaluate(model, tokenizer, dest, name, tasks=TASKS):
    for task in tasks:
        result = dest / f"{task}.json"
        if result.is_file():
            continue
        def update(i, n):
            put(dest / "progress.json", {"message": f"{task} {i}/{n}"})
        update(0, "…")
        if task in {"c4", "wikitext2"}:
            scores = perplexity(model, tokens(tokenizer, task), update)
        elif task in {"ceval", "mmlu"}:
            scores = score_choices(model, tokenizer, get(DATA / f"{task}.json"), dest, task, name)
        else:
            scores = evaluate_continuations(model, tokenizer, get(DATA / f"{task}.json"), dest, task, update)
        put(result, scores)


def opt_state(params):
    return {name: tensor.detach().cpu().clone() for name, tensor in params.items()}


@torch.no_grad()
def restore(params, state):
    if set(params) != set(state):
        raise RuntimeError("Parameter names differ from the saved run")
    for name, value in params.items():
        value.copy_(state[name])


def train(model, tokenizer, name, arm, dest, smoke=False, router_update=True):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params:
        raise RuntimeError("No trainable parameters")
    if smoke:
        text = "\n\n".join(row["prompt"] for row in get(DATA / "ceval.json")[:36])
        ids = tokenizer.encode(text, add_special_tokens=False)
        rows = torch.tensor((ids * math.ceil(2048 / len(ids)))[:2048], dtype=torch.long)[None]
    else:
        rows = tokens(tokenizer, "c4_score", 128) if arm == "step" else tokens(tokenizer, "c4_train", 2048)
    monitor = None if smoke or arm == "step" else tokens(tokenizer, "c4_monitor")
    lr = 1e-4 if arm == "step" else 3e-4 if arm == "direct" else 3e-5 if arm == "observable" else 6e-5
    steps = 128 if arm == "step" else 4096
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.1, eps=1e-6, fused=True)
    device = model.get_input_embeddings().weight.device
    rng = random.Random(42)
    order = list(range(len(rows)))
    indexes = []
    for _ in range(steps // len(rows)):
        rng.shuffle(order)
        indexes.extend(order)
    assert len(indexes) == steps
    progress = dest / "progress.json"
    best_file, resume = dest / "best.pt", dest / "resume.pt"
    selected_file = dest / "training.json"
    selected = get(selected_file)
    if selected and not smoke:
        restore(params, torch.load(best_file, map_location="cpu", weights_only=True)["parameters"])
        return
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if resume.is_file() and not smoke:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        restore(params, saved["parameters"])
        optimizer.load_state_dict(saved["optimizer"])
        completed = saved["step"]
        history = saved["history"]
        elapsed = saved["elapsed"]
        del saved
    else:
        completed, history, elapsed = 0, [], 0.
    if smoke:
        checks = indexes[:1]
    else:
        checks = indexes[completed:]

    def validation(step):
        def status(i, n):
            put(progress, {"message": f"训练 {step}/{steps} · C4 monitor {i}/{n}"})
        value = perplexity(model, monitor, status)
        record = {"step": step, "mean_loss": value["mean_loss"], "perplexity": value["perplexity"]}
        if not history or record["mean_loss"] < min(x["mean_loss"] for x in history):
            atomic_save({"parameters": opt_state(params), "step": step}, best_file)
        history.append(record)

    if not smoke and monitor and not history:
        validation(0)

    for step, i in enumerate(checks, completed + 1):
        batch = rows[i][None].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = lm_loss(model, batch, True)
        loss.backward()
        if step == 1:
            grads = {}
            for key, value in params.items():
                if value.grad is None:
                    raise RuntimeError(f"Missing first-step gradient: {key}")
                grads[key] = float(value.grad.float().norm())
            assert all(math.isfinite(x) for x in grads.values())
            if router_update:
                assert any(x > 0 for key, x in grads.items() if ".gate." in key)
            if arm in {"full", "classical", "random", "grouped", "observable"}:
                assert any(x > 0 for key, x in grads.items() if "bias_generator" in key)
            put(dest / "first_gradients.json", grads)
        optimizer.step()
        if step == 1 or step % 8 == 0:
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss at step {step}")
            put(progress, {"message": f"训练 {step}/{steps} · loss {value:.4f}"})
            print(f"step {step}/{steps} loss={value:.6f}", flush=True)
        if not smoke and monitor and step % 512 == 0:
            validation(step)
        if not smoke and (step % 512 == 0 or step == steps):
            atomic_save({"parameters": opt_state(params), "optimizer": optimizer.state_dict(),
                         "step": step, "history": history, "elapsed": elapsed + time.monotonic() - start}, resume)
    if smoke:
        return
    if not monitor:
        atomic_save({"parameters": opt_state(params), "step": steps}, best_file)
    chosen = torch.load(best_file, map_location="cpu", weights_only=True)
    restore(params, chosen["parameters"])
    put(selected_file, {"steps": steps, "best_step": chosen["step"], "validation": history,
                        "trainable_parameters": sum(p.numel() for p in params.values()),
                        "total_seconds": elapsed + time.monotonic() - start,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "c4_manifest_sha256": hashlib.sha256((DATA / "c4_manifest.json").read_bytes()).hexdigest()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("calibrate", "fit", "baseline", "smoke"))
    parser.add_argument("--model", choices=("glm", "moon"), default="moon")
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--arm", default="original")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--router", choices=("joint", "frozen"), default="joint")
    args = parser.parse_args()
    name = group(args.model, args.k, args.arm)
    if args.router == "frozen" and args.action != "calibrate":
        name += "_frozen"
    if args.action == "smoke":
        name += "_smoke"
    if args.action == "calibrate":
        name = f"{args.model}_calibration"
    dest = ROOT / "results" / name
    put(dest / "progress.json", {"message": "加载权重"})
    model, tokenizer = load_model(args.model)
    if args.action == "calibrate":
        from moec.glm47.paper import calibrate as calibrate_glm
        from moec.moonlight.paper import calibrate as calibrate_moon

        def update(details, message):
            put(dest / "progress.json", {"message": message})
            if details:
                put(dest / "forward_parity.json", details)
        calibrate = calibrate_glm if args.model == "glm" else calibrate_moon
        table = calibrate(model, tokens(tokenizer, "c4_score", 128), tokens(tokenizer, "c4_mean", 128), update)
        atomic_save(table, DATA / f"{args.model}_calibration.pt")
        return
    layers = {}
    if args.action != "baseline":
        layers = setup_model(model, args.model, args.k, args.arm, args.router == "joint")
        torch.cuda.empty_cache()
    if args.arm in {"full", "classical", "random", "grouped", "observable", "direct", "step"}:
        train(model, tokenizer, args.model, args.arm, dest,
              smoke=args.action == "smoke", router_update=args.router == "joint")
    if args.action != "smoke":
        if args.arm in {"full", "classical", "random", "grouped", "observable", "direct", "step", "mean"}:
            if args.model == "glm":
                from moec.glm47.checkpoint import save_step_overlay

                overlay_dir = dest / "overlay"
                if not overlay_dir.exists():
                    save_step_overlay(model, overlay_dir, str(required_path("glm_model")))
            export_lookup(model, tokenizer, args.model, layers, dest)
        evaluate(model, tokenizer, dest, args.model, args.tasks)
    put(dest / "progress.json", {"message": "完成"})


if __name__ == "__main__":
    main()
