"""Moonlight MoE calibration and differentiable recovery dispatch."""

import math
from pathlib import Path

import torch
from torch import nn


def moe_layers(model):
    return {i: layer for i, layer in enumerate(model.model.layers) if hasattr(layer.mlp, "gate")}


def statistic(device, experts, hidden):
    return {
        "count": torch.zeros(experts, device=device, dtype=torch.int64),
        "norm": torch.zeros(experts, device=device, dtype=torch.float64),
        "weighted_norm": torch.zeros(experts, device=device, dtype=torch.float64),
        "output": torch.zeros(experts, hidden, device=device, dtype=torch.float64),
    }


class MoonLayer(nn.Module):
    def __init__(self, original, keep=None, means=None, raw_pruning=False):
        super().__init__()
        self.gate = original.gate
        self.shared_experts = original.shared_experts
        n, hidden = self.gate.weight.shape
        device = self.gate.weight.device
        keep = list(range(n)) if keep is None else list(keep)
        self.kept = frozenset(keep)
        self.bias_generator = None
        self.stats = None
        self.critical = None
        self.route_record = None
        self.step_mask = None
        self.observer = None
        if raw_pruning:
            ids = torch.tensor(keep, device=device)
            self.gate.weight = nn.Parameter(self.gate.weight.detach()[ids], requires_grad=False)
            self.gate.e_score_correction_bias = nn.Parameter(
                self.gate.e_score_correction_bias.detach()[ids], requires_grad=False
            )
            self.gate.n_routed_experts = len(keep)
            self.experts = nn.ModuleList(original.experts[i] for i in keep)
            self.kept = frozenset(range(len(keep)))
        else:
            self.experts = nn.ModuleList(expert if i in self.kept else None
                                         for i, expert in enumerate(original.experts))
        deleted = [i for i in range(n) if i not in self.kept] if not raw_pruning else []
        self.register_buffer("pruned_ids", torch.tensor(deleted, dtype=torch.long, device=device))
        if means is not None:
            self.pruned_bias = nn.Parameter(means.to(device=device, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("pruned_bias", None)

    def current_bias_table(self):
        if self.bias_generator is None:
            return self.pruned_bias
        means = self.pruned_bias.index_select(0, self.pruned_ids)
        return self.pruned_bias.index_add(0, self.pruned_ids, self.bias_generator(means))

    def update_statistics(self, expert, token_ids, weights, values):
        weight = weights.float()
        norms = values.float().norm(dim=-1)
        if self.stats is not None:
            self.stats["count"][expert] += len(values)
            self.stats["norm"][expert] += norms.sum(dtype=torch.float64)
            self.stats["weighted_norm"][expert] += (norms * weight).sum(dtype=torch.float64)
            self.stats["output"][expert] += values.sum(dim=0, dtype=torch.float64)
        if self.critical is not None:
            select = self.step_mask[token_ids]
            self.critical["count"][expert] += select.sum()
            self.critical["weighted_norm"][expert] += (norms * weight * select).sum(dtype=torch.float64)
            self.critical["output"][expert] += (values * select[:, None]).sum(dim=0, dtype=torch.float64)

    def forward(self, hidden_states):
        # The official gate is differentiable in eval mode. Keep its FP32
        # routing and use the selected scores as differentiable mixture weights.
        self.gate.eval()
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            ids, weights = self.gate(hidden_states)
        if self.observer is not None:
            self.observer.begin(ids)
        if self.route_record is not None:
            self.route_record.append((ids.detach().cpu(), weights.detach().cpu()))
        order = ids.flatten().argsort()
        token_ids = order // ids.shape[1]
        flat_input = hidden_states.reshape(-1, hidden_states.shape[-1])
        ordered_input = flat_input.index_select(0, token_ids)
        weight = weights.flatten().index_select(0, order)
        counts = torch.bincount(ids.flatten(), minlength=len(self.experts)).tolist()
        outputs = []
        bias = self.current_bias_table()
        offset = 0
        for expert, count in enumerate(counts):
            if not count:
                continue
            end = offset + count
            if expert in self.kept:
                values = self.experts[expert](ordered_input[offset:end])
            else:
                values = bias[expert].to(ordered_input.dtype).expand(count, -1)
            if self.stats is not None or self.critical is not None:
                self.update_statistics(expert, token_ids[offset:end], weight[offset:end], values)
            if self.observer is not None:
                self.observer(expert, token_ids[offset:end], weight[offset:end], values)
            outputs.append(values)
            offset = end
        if self.observer is not None:
            self.observer.end()
        ordered_output = torch.cat(outputs)
        routed = torch.empty_like(ordered_output)
        # Restore exactly the official top-k slot order before the FP32 sum.
        routed = routed.index_copy(0, order, ordered_output)
        routed = (routed.view(*ids.shape, -1).to(weights.dtype) * weights[..., None]).sum(dim=1)
        return routed.to(hidden_states.dtype).view_as(hidden_states) + self.shared_experts(hidden_states)


def replace(model, table=None, k=None, arm=None):
    for i, layer in moe_layers(model).items():
        keep, means = None, None
        if table is not None:
            stats = table[i]
            score = stats["step" if arm == "step" else arm if arm in {"man", "reap"} else "man"]
            keep = sorted(sorted(range(len(score)), key=lambda e: (-float(score[e]), e))[:k])
            if arm not in {"man", "reap"}:
                means = stats["step_means" if arm == "step" else "means"].clone()
                means[keep] = 0
        layer.mlp = MoonLayer(layer.mlp, keep, means, arm in {"man", "reap"})
    return model


@torch.inference_mode()
def calibrate(model, score_blocks, mean_blocks, progress):
    input_device = model.get_input_embeddings().weight.device
    smoke = score_blocks[:1, :64].to(input_device)
    official_routes = {}
    handles = []
    for i, layer in moe_layers(model).items():
        def remember(_module, _inputs, output, i=i):
            official_routes[i] = tuple(x.detach().cpu() for x in output)
        handles.append(layer.mlp.gate.register_forward_hook(remember))
    reference = model(input_ids=smoke, use_cache=False).logits
    for handle in handles:
        handle.remove()
    replace(model)
    layers = {i: layer.mlp for i, layer in moe_layers(model).items()}
    for mlp in layers.values():
        mlp.route_record = []
    actual = model(input_ids=smoke, use_cache=False).logits
    for i, mlp in layers.items():
        ids, weights = mlp.route_record[0]
        assert torch.equal(official_routes[i][0], ids)
        torch.testing.assert_close(official_routes[i][1], weights, rtol=0, atol=0)
        mlp.route_record = None
    torch.testing.assert_close(reference, actual, rtol=0, atol=0)
    progress({"max_logits_error": float((reference - actual).abs().max())}, "官方前向对齐")
    del reference, actual

    selected_total = 0
    for i, layer in moe_layers(model).items():
        mlp = layer.mlp
        device = mlp.gate.weight.device
        experts, hidden = mlp.gate.weight.shape
        mlp.stats = statistic(device, experts, hidden)
        mlp.critical = statistic(device, experts, hidden)

        def critical_hook(_module, _inputs, output, mlp=mlp):
            attn = output[1]
            scores = attn[:, :, -1, :].float().amax(dim=1)
            positions = scores.topk(math.ceil(scores.shape[-1] * 0.5), dim=-1).indices
            mlp.step_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, positions, True).flatten()
            return (output[0], None, *output[2:])

        handles.append(layer.self_attn.register_forward_hook(critical_hook))
    for step, block in enumerate(score_blocks, 1):
        model.model(input_ids=block[None].to(input_device), use_cache=False, output_attentions=True)
        selected_total += math.ceil(block.numel() * 0.5)
        if step % 8 == 0:
            progress(None, f"校准打分 {step}/{len(score_blocks)}")
    for handle in handles:
        handle.remove()
    table = {}
    for i, mlp in layers.items():
        score, step = mlp.stats, mlp.critical
        count = score["count"].clamp_min(1)
        crit_count = step["count"].clamp_min(1)
        frequency = step["count"] / selected_total
        # STEP's contribution uses the selected-token denominator.
        table[i] = {
            "man": (score["norm"] / count).cpu(),
            "reap": (score["weighted_norm"] / count).cpu(),
            "step": (frequency * (step["weighted_norm"] / selected_total).clamp_min(0).sqrt()).cpu(),
            "step_means": (step["output"] / crit_count[:, None]).float().cpu(),
            "hits": score["count"].cpu(),
        }
        mlp.critical = None
        experts, hidden = mlp.gate.weight.shape
        mlp.stats = statistic(mlp.gate.weight.device, experts, hidden)
    for step, block in enumerate(mean_blocks, 1):
        model.model(input_ids=block[None].to(input_device), use_cache=False)
        if step % 8 == 0:
            progress(None, f"校准均值 {step}/{len(mean_blocks)}")
    for i, mlp in layers.items():
        stats = mlp.stats
        table[i]["means"] = (stats["output"] / stats["count"].clamp_min(1)[:, None]).float().cpu()
        table[i]["mean_hits"] = stats["count"].cpu()
        mlp.stats = None
    return table
