"""Save and load compact STEP overlays for GLM-4.7-Flash."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .collector import discover_moe_layer_indices
from .pruned_experts import StepPrunedExperts
from .replacement.quantum import GeneratedStepPrunedExperts
from .replacement.pauli_observable import PAULI_BASIS_VERSION
from .replacement.structured_quantum import StructuredStepPrunedExperts


OVERLAY_FORMAT_VERSION = 1
DELTA_OVERLAY_FORMAT_VERSION = 2


def _restore_router(mlp, tensors: dict) -> None:
    weight = tensors.get("router_weight")
    if weight is None:
        return  # Router weights are optional in the overlay format.
    target = mlp.gate.weight
    if weight.shape != target.shape:
        raise ValueError("Saved router weight shape does not match the model")
    with torch.no_grad():
        target.copy_(weight.to(device=target.device, dtype=target.dtype))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_step_overlay(
    model,
    output_dir: str | Path,
    base_model_path: str,
    extra_manifest: dict | None = None,
    source_overlay_dir: str | Path | None = None,
) -> Path:
    """Save full compact experts or a bias-only delta over an existing overlay."""

    output_dir = Path(output_dir)
    source_overlay = (
        Path(source_overlay_dir).resolve() if source_overlay_dir is not None else None
    )
    if source_overlay is not None and not (source_overlay / "step_overlay.json").is_file():
        raise FileNotFoundError(source_overlay / "step_overlay.json")
    if source_overlay is not None:
        source_manifest = json.loads(
            (source_overlay / "step_overlay.json").read_text(encoding="utf-8")
        )
        if source_manifest.get("format_version") != OVERLAY_FORMAT_VERSION:
            raise ValueError("A bias-only delta requires a full v1 source overlay")
    output_dir.mkdir(parents=True, exist_ok=False)
    layer_meta: dict[str, dict] = {}
    for layer_idx in discover_moe_layer_indices(model):
        mlp = model.model.layers[layer_idx].mlp
        experts = mlp.experts
        if not isinstance(experts, StepPrunedExperts):
            raise ValueError(f"Layer {layer_idx} is not STEP-pruned")
        with torch.no_grad():
            materialized_bias = experts.current_bias_table().detach().to(
                dtype=experts.pruned_bias.dtype
            )
        file_name = f"layer_{layer_idx:02d}.safetensors"
        tensors = {
            "pruned_bias": materialized_bias.cpu().contiguous(),
            "router_weight": mlp.gate.weight.detach().cpu().contiguous(),
        }
        if source_overlay is None:
            tensors.update(
                {
                    "gate_up_proj": experts.gate_up_proj.detach().cpu().contiguous(),
                    "down_proj": experts.down_proj.detach().cpu().contiguous(),
                    "keep_ids": experts.keep_ids.detach().cpu().contiguous(),
                }
            )
        save_file(tensors, str(output_dir / file_name))
        layer_meta[str(layer_idx)] = {
            "retained_experts": int(experts.keep_ids.numel()),
            "original_experts": experts.num_experts,
            "keep_ids": experts.keep_ids.detach().cpu().tolist(),
            "file": file_name,
        }
        if isinstance(experts, GeneratedStepPrunedExperts):
            generator = experts.bias_generator
            quantum_file = f"layer_{layer_idx:02d}.generator.safetensors"
            state = {
                "mean_bias": experts.pruned_bias.detach().cpu().contiguous(),
                "projection_weight": generator.projection.weight.detach().cpu().contiguous(),
                "projection_bias": generator.projection.bias.detach().cpu().contiguous(),
            }
            if generator.circuit is not None:
                state["theta"] = generator.circuit.theta.detach().cpu().contiguous()
            if generator.latent is not None:
                state["latent"] = generator.latent.detach().cpu().contiguous()
            if generator.fixed_readout is not None:
                state["fixed_readout"] = generator.fixed_readout.detach().cpu().contiguous()
            save_file(state, str(output_dir / quantum_file))
            layer_meta[str(layer_idx)]["generator"] = {
                **experts.generator_metadata(),
                "file": quantum_file,
            }
        elif isinstance(experts, StructuredStepPrunedExperts):
            generator_file = f"layer_{layer_idx:02d}.generator.safetensors"
            state = {
                "mean_bias": experts.pruned_bias.detach().cpu().contiguous(),
                "pruned_ids": experts.pruned_ids.detach().cpu().contiguous(),
            }
            state.update({
                f"generator.{key}": value.detach().cpu().contiguous()
                for key, value in experts.bias_generator.state_dict().items()
            })
            save_file(state, str(output_dir / generator_file))
            layer_meta[str(layer_idx)]["generator"] = {
                **experts.generator_metadata(),
                "file": generator_file,
            }
    manifest = {
        "format": "glm47-step-overlay",
        "format_version": (
            DELTA_OVERLAY_FORMAT_VERSION if source_overlay else OVERLAY_FORMAT_VERSION
        ),
        "base_model_path": base_model_path,
        "model_type": model.config.model_type,
        "layers": layer_meta,
    }
    if source_overlay is not None:
        manifest["source_overlay_dir"] = str(source_overlay)
        manifest["source_manifest_sha256"] = _sha256_file(
            source_overlay / "step_overlay.json"
        )
    if extra_manifest:
        manifest.update(extra_manifest)
    (output_dir / "step_overlay.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return output_dir


def load_step_overlay(model, input_dir: str | Path) -> dict:
    """Apply a saved compact overlay to an already loaded base model."""

    input_dir = Path(input_dir)
    manifest = json.loads((input_dir / "step_overlay.json").read_text(encoding="utf-8"))
    version = manifest.get("format_version")
    if version not in {OVERLAY_FORMAT_VERSION, DELTA_OVERLAY_FORMAT_VERSION}:
        raise ValueError(f"Unsupported overlay format: {manifest}")
    if manifest.get("model_type") != getattr(model.config, "model_type", None):
        raise ValueError("Overlay model_type does not match the loaded base model")
    if version == DELTA_OVERLAY_FORMAT_VERSION:
        source_overlay = Path(manifest["source_overlay_dir"]).resolve()
        if source_overlay == input_dir.resolve():
            raise ValueError("A delta overlay cannot reference itself")
        source_manifest_path = source_overlay / "step_overlay.json"
        if _sha256_file(source_manifest_path) != manifest["source_manifest_sha256"]:
            raise ValueError("Source overlay manifest hash has changed")
        source_header = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_header.get("format_version") != OVERLAY_FORMAT_VERSION:
            raise ValueError("A bias-only delta requires a full v1 source overlay")
        source_manifest = load_step_overlay(model, source_overlay)
        if set(manifest["layers"]) != set(source_manifest["layers"]):
            raise ValueError("Delta overlay layers differ from source overlay")
        for layer_idx_text, layer_meta in manifest["layers"].items():
            layer_idx = int(layer_idx_text)
            if layer_meta["keep_ids"] != source_manifest["layers"][layer_idx_text]["keep_ids"]:
                raise ValueError(f"Delta overlay keep IDs differ at layer {layer_idx}")
            tensors = load_file(str(input_dir / layer_meta["file"]), device="cpu")
            experts = model.model.layers[layer_idx].mlp.experts
            bias = tensors["pruned_bias"].to(
                device=experts.pruned_bias.device, dtype=experts.pruned_bias.dtype
            )
            if bias.shape != experts.pruned_bias.shape:
                raise ValueError(f"Delta overlay bias shape differs at layer {layer_idx}")
            with torch.no_grad():
                experts.pruned_bias.copy_(bias)
            _restore_router(model.model.layers[layer_idx].mlp, tensors)
        model.config.step_pruning = manifest
        return manifest
    for layer_idx_text, layer_meta in manifest["layers"].items():
        layer_idx = int(layer_idx_text)
        tensors = load_file(str(input_dir / layer_meta["file"]), device="cpu")
        reference = model.model.layers[layer_idx].mlp.experts
        model.model.layers[layer_idx].mlp.experts = StepPrunedExperts.from_tensors(
            reference_module=reference,
            gate_up_proj=tensors["gate_up_proj"],
            down_proj=tensors["down_proj"],
            keep_ids=tensors["keep_ids"],
            pruned_bias=tensors["pruned_bias"],
        )
        _restore_router(model.model.layers[layer_idx].mlp, tensors)
        del tensors
    model.config.step_pruning = manifest
    return manifest


def load_bias_table_only(model, input_dir: str | Path) -> dict:
    """Swap materialized bias tables when the packed expert IDs already match."""

    input_dir = Path(input_dir)
    manifest = json.loads((input_dir / "step_overlay.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") not in {
        OVERLAY_FORMAT_VERSION, DELTA_OVERLAY_FORMAT_VERSION
    }:
        raise ValueError("Unsupported overlay format")
    if manifest.get("model_type") != getattr(model.config, "model_type", None):
        raise ValueError("Overlay model_type does not match the loaded base model")
    current_layers = set(discover_moe_layer_indices(model))
    if {int(index) for index in manifest["layers"]} != current_layers:
        raise ValueError("Overlay layers differ from the already pruned model")
    if manifest["format_version"] == DELTA_OVERLAY_FORMAT_VERSION:
        source = Path(manifest["source_overlay_dir"])
        source_manifest_path = source / "step_overlay.json"
        if _sha256_file(source_manifest_path) != manifest["source_manifest_sha256"]:
            raise ValueError("Source overlay manifest hash has changed")
        source_header = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_header.get("format_version") != OVERLAY_FORMAT_VERSION:
            raise ValueError("A bias-only delta requires a full v1 source overlay")
    for layer_text, metadata in manifest["layers"].items():
        experts = model.model.layers[int(layer_text)].mlp.experts
        if not isinstance(experts, StepPrunedExperts) or isinstance(
            experts, (GeneratedStepPrunedExperts, StructuredStepPrunedExperts)
        ):
            raise ValueError(f"Layer {layer_text} is not a materialized STEP pruning")
        if experts.keep_ids.tolist() != metadata["keep_ids"]:
            raise ValueError(f"Retained expert IDs differ at layer {layer_text}")
    for layer_text, metadata in manifest["layers"].items():
        experts = model.model.layers[int(layer_text)].mlp.experts
        with safe_open(
            str(input_dir / metadata["file"]), framework="pt", device="cpu"
        ) as file:
            bias = file.get_tensor("pruned_bias")
            router = file.get_tensor("router_weight") if "router_weight" in file.keys() else None
        if bias.shape != experts.pruned_bias.shape:
            raise ValueError(f"Bias shape differs at layer {layer_text}")
        with torch.no_grad():
            experts.pruned_bias.copy_(
                bias.to(device=experts.pruned_bias.device, dtype=experts.pruned_bias.dtype)
            )
        if router is not None:
            _restore_router(model.model.layers[int(layer_text)].mlp, {"router_weight": router})
    model.config.step_pruning = manifest
    return manifest


def load_generated_training_overlay(model, input_dir: str | Path) -> dict:
    """Restore trainable generators from a saved materialized overlay."""

    manifest = load_step_overlay(model, input_dir)
    input_dir = Path(input_dir)
    name_to_mode = {
        "quantum_mean_offset": "pqc",
        "frozen_quantum_mean_offset": "frozen_pqc",
        "fixed_classical_mean_offset": "fixed_classical",
        "classical_latent_mean_offset": "classical_latent",
    }
    structured_modes = {
        "grouped_quantum_mean_offset": "grouped_pqc",
        "observable_quantum_mean_offset": "observable_pqc",
    }
    for layer_idx_text, layer_meta in manifest["layers"].items():
        layer_idx = int(layer_idx_text)
        metadata = layer_meta.get("generator")
        if metadata is None:
            raise ValueError(f"Layer {layer_idx} has no saved bias generator")
        if metadata.get("name") not in {*name_to_mode, *structured_modes}:
            raise ValueError(f"Unsupported generator: {metadata.get('name')!r}")
        tensors = load_file(str(input_dir / metadata["file"]), device="cpu")
        original = model.model.layers[layer_idx].mlp.experts
        materialized_bias = original.pruned_bias.detach().clone()
        if metadata["name"] in structured_modes:
            expected_ids = torch.where(original.pruned_mask.cpu())[0]
            if not torch.equal(tensors["pruned_ids"], expected_ids):
                raise ValueError(f"Pruned expert IDs differ at layer {layer_idx}")
            if metadata["name"] == "observable_quantum_mean_offset" and (
                metadata.get("pauli_basis_version") != PAULI_BASIS_VERSION
            ):
                raise ValueError("Unsupported saved Pauli basis version")
            with torch.no_grad():
                original.pruned_bias.copy_(tensors["mean_bias"].to(original.pruned_bias.device))
            sharing = metadata["dense_sharing"]
            if sharing not in {"grouped", "per_expert"}:
                raise ValueError("Unsupported saved dense sharing mode")
            generated = StructuredStepPrunedExperts.from_step_module(
                original,
                mode=structured_modes[metadata["name"]],
                num_qubits=int(metadata["num_qubits"]),
                depth=int(metadata["depth"]),
                seed=int(metadata["seed"]),
                ansatz=metadata.get("ansatz", "ry_rz_cz"),
                num_groups=int(metadata["num_groups"]) if sharing == "grouped" else None,
                grouping=metadata["grouping"],
                pauli_max_weight=int(metadata.get("pauli_max_weight", 3)),
                pauli_weight_rule=metadata.get("pauli_weight_rule", "at_most"),
                encoder_hidden=int(metadata.get("encoder_hidden", 32)),
                coefficient_rank=int(metadata.get("coefficient_rank", 16)),
                group_ids=tensors["generator.group_ids"],
            )
            generator = generated.bias_generator
            if generator.mode == "observable_pqc" and (
                metadata.get("pauli_basis_count") != len(generator.observables.words)
                or metadata.get("pauli_basis_sha256") != generator.observables.basis_sha256
            ):
                raise ValueError("Saved Pauli basis differs from the reconstructed basis")
            generator.load_state_dict({
                key.removeprefix("generator."): value
                for key, value in tensors.items() if key.startswith("generator.")
            }, strict=True)
            with torch.no_grad():
                actual_bias = generated.current_bias_table().float()
                expected_bias = materialized_bias.float()
                if not torch.allclose(
                    actual_bias, expected_bias,
                    rtol=0.02, atol=1e-4,
                ):
                    max_error = (actual_bias - expected_bias).abs().max().item()
                    raise ValueError(
                        f"Structured generator cannot reproduce saved bias at layer {layer_idx}; "
                        f"max_abs_error={max_error:.6g}"
                    )
            model.model.layers[layer_idx].mlp.experts = generated
            continue
        with torch.no_grad():
            original.pruned_bias.copy_(
                tensors["mean_bias"].to(original.pruned_bias.device)
            )
        generated = GeneratedStepPrunedExperts.from_step_module(
            original,
            num_qubits=int(metadata["num_qubits"]),
            depth=int(metadata["depth"]),
            seed=int(metadata["seed"]),
            mode=name_to_mode[metadata["name"]],
            ansatz=metadata.get("ansatz", "ry_rz_cz"),
        )
        generator = generated.bias_generator
        with torch.no_grad():
            if generator.circuit is not None:
                generator.circuit.theta.copy_(
                    tensors["theta"].to(generator.circuit.theta.device)
                )
            generator.projection.weight.copy_(
                tensors["projection_weight"].to(generator.projection.weight.device)
            )
            generator.projection.bias.copy_(
                tensors["projection_bias"].to(generator.projection.bias.device)
            )
            if generator.latent is not None:
                generator.latent.copy_(tensors["latent"].to(generator.latent.device))
            if generator.fixed_readout is not None:
                generator.fixed_readout.copy_(
                    tensors["fixed_readout"].to(generator.fixed_readout.device)
                )
            # The circuit's FP32 readout can differ slightly between CPU and CUDA.
            # Reconcile the trainable intercept with the saved inference bias;
            # a few BF16 rounding ties may remain across devices.
            for _ in range(3):
                actual = generated.current_bias_table()
                correction = (
                    materialized_bias.float() - actual.float()
                ).index_select(0, generated.pruned_ids).reshape(-1)
                if not torch.any(correction):
                    break
                generator.projection.bias.add_(correction)
            if not torch.allclose(
                generated.current_bias_table().float(),
                materialized_bias.float(),
                rtol=0.02,
                atol=2e-6,
            ):
                raise ValueError(
                    f"Generated bias cannot reproduce saved inference bias at layer {layer_idx}"
                )
        model.model.layers[layer_idx].mlp.experts = generated
    return manifest
