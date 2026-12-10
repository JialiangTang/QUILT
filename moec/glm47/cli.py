"""Command line entry points for the GLM-4.7-Flash STEP workflow."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .checkpoint import load_step_overlay, save_step_overlay
from .collector import Glm47StepCollector, StepStatistics
from .data import build_calibration_dataloader
from .evaluation import evaluate_perplexity
from .experiment import ExperimentRunRecorder, ExperimentSpec, build_selection_plan
from .experiment.identity import configuration_sha256
from .importance import available_scorers
from .performance import (
    NvidiaSmiSampler,
    benchmark_generation_matrix,
    synchronize_all_cuda,
    write_memory_trace_csv,
)
from .pruned_experts import apply_pruning_plan, apply_step_pruning
from .replacement.quantum import apply_generated_bias
from .replacement.structured_quantum import apply_structured_generated_bias
from .recovery import (
    DatasetRecipe,
    RecoveryConfig,
    build_recovery_dataloader,
    train_recovery,
)
from .training import finetune_step_biases


def checkpoint_status(model_path: str | Path) -> dict:
    """Inspect local shard completeness without opening model tensors."""

    model_path = Path(model_path)
    incomplete = sorted(str(path.name) for path in model_path.glob("*.incomplete"))
    index_path = model_path / "model.safetensors.index.json"
    single_path = model_path / "model.safetensors"
    expected: list[str] = []
    missing: list[str] = []
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        expected = sorted(set(index.get("weight_map", {}).values()))
        missing = [name for name in expected if not (model_path / name).is_file()]
    complete = (
        not incomplete and not missing and (bool(expected) or single_path.is_file())
    )
    return {
        "model_path": str(model_path),
        "complete": complete,
        "incomplete_files": incomplete,
        "index_present": index_path.is_file(),
        "expected_shards": len(expected),
        "missing_shards": missing,
    }


def require_complete_checkpoint(model_path: str | Path) -> None:
    status = checkpoint_status(model_path)
    if not status["complete"]:
        raise RuntimeError(
            "Model checkpoint is not complete; refusing to start STEP collection/build: "
            + json.dumps(status, ensure_ascii=False)
        )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reset_cuda_peaks() -> None:
    for device_idx in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device_idx)


def cuda_runtime_report() -> list[dict]:
    return [
        {
            "index": device_idx,
            "name": torch.cuda.get_device_name(device_idx),
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device_idx),
            "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(device_idx),
        }
        for device_idx in range(torch.cuda.device_count())
    ]


def load_model(model_path: str, attention_backend: str):
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attention_backend,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )


def inspect_command(args) -> None:
    config = AutoConfig.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True
    )
    if config.model_type != "glm4_moe_lite":
        raise ValueError(f"Expected glm4_moe_lite, got {config.model_type}")
    dense_layers = int(getattr(config, "first_k_dense_replace", 1))
    moe_layers = int(config.num_hidden_layers) - dense_layers
    per_expert = 3 * int(config.hidden_size) * int(config.moe_intermediate_size)
    report = {
        "checkpoint": checkpoint_status(args.model_path),
        "model_type": config.model_type,
        "hidden_size": int(config.hidden_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
        "routed_experts_per_layer": int(config.n_routed_experts),
        "shared_experts_per_layer": int(config.n_shared_experts),
        "experts_per_token": int(config.num_experts_per_tok),
        "routed_expert_weights": per_expert,
        "total_routed_experts": moe_layers * int(config.n_routed_experts),
        "total_routed_expert_weights": moe_layers
        * int(config.n_routed_experts)
        * per_expert,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def collect_command(args) -> None:
    require_complete_checkpoint(args.model_path)
    command_started = time.perf_counter()
    calibration_path = Path(args.calibration_file).resolve()
    calibration = {
        "path": str(calibration_path),
        "size_bytes": calibration_path.stat().st_size,
        "sha256": sha256_file(calibration_path),
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True, use_fast=True
    )
    dataloader = build_calibration_dataloader(
        data_file=args.calibration_file,
        tokenizer=tokenizer,
        block_size=args.block_size,
        max_steps=args.max_steps,
        seed=args.seed,
        batch_size=1,
        num_workers=args.num_workers,
    )
    data_ready = time.perf_counter()
    attention_backend = "sdpa" if args.tau == 1.0 else "eager"
    model = load_model(args.model_path, attention_backend=attention_backend)
    model_ready = time.perf_counter()
    reset_cuda_peaks()
    collector = Glm47StepCollector(model, tau=args.tau)
    statistics = collector.collect(dataloader, max_steps=args.max_steps)
    collection_done = time.perf_counter()
    statistics.save(args.output_dir)
    output_dir = Path(args.output_dir)
    run_manifest = {
        "format": "glm47-step-collection-run",
        "model_path": str(Path(args.model_path).resolve()),
        "checkpoint": checkpoint_status(args.model_path),
        "calibration": calibration,
        "parameters": {
            "max_steps": args.max_steps,
            "block_size": args.block_size,
            "tau": args.tau,
            "seed": args.seed,
            "batch_size": 1,
            "num_workers": args.num_workers,
            "attention_backend": attention_backend,
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "timing_seconds": {
            "data_preparation": data_ready - command_started,
            "model_loading": model_ready - data_ready,
            "statistics_collection": collection_done - model_ready,
            "total_before_serialization": collection_done - command_started,
        },
        "cuda_devices": cuda_runtime_report(),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "collected",
                "output_dir": args.output_dir,
                "run_manifest": str(output_dir / "run_manifest.json"),
            },
            indent=2,
        )
    )


def build_command(args) -> None:
    require_complete_checkpoint(args.model_path)
    command_started = time.perf_counter()
    statistics_path = Path(args.statistics_dir).resolve()
    statistics_files = {
        name: {
            "path": str(statistics_path / name),
            "sha256": sha256_file(statistics_path / name),
            "size_bytes": (statistics_path / name).stat().st_size,
        }
        for name in ("step_stats.json", "step_stats.safetensors")
    }
    statistics = StepStatistics.load(args.statistics_dir)
    statistics_ready = time.perf_counter()
    model = load_model(args.model_path, attention_backend="sdpa")
    model_ready = time.perf_counter()
    reset_cuda_peaks()
    pruning_manifest = apply_step_pruning(
        model,
        statistics=statistics,
        preserve_n_experts=args.preserve_n_experts,
        ranking_metric=args.ranking_metric,
    )
    pruning_done = time.perf_counter()
    losses: list[float] = []
    calibration = None
    data_ready = pruning_done
    if args.bias_steps > 0:
        calibration_path = Path(args.calibration_file).resolve()
        calibration = {
            "path": str(calibration_path),
            "size_bytes": calibration_path.stat().st_size,
            "sha256": sha256_file(calibration_path),
        }
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            trust_remote_code=False,
            local_files_only=True,
            use_fast=True,
        )
        dataloader = build_calibration_dataloader(
            data_file=args.calibration_file,
            tokenizer=tokenizer,
            block_size=args.block_size,
            max_steps=max(args.bias_steps, 1),
            seed=args.seed,
            batch_size=1,
            num_workers=args.num_workers,
        )
        data_ready = time.perf_counter()
        losses = finetune_step_biases(
            model,
            dataloader=dataloader,
            max_steps=args.bias_steps,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            train_router=args.train_router,
        )
    bias_done = time.perf_counter()
    extra_manifest = {
        "statistics_dir": str(statistics_path),
        "statistics_files": statistics_files,
        "pruning": pruning_manifest,
        "bias_update": {
            "steps": args.bias_steps,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "train_router": args.train_router,
            "first_loss": losses[0] if losses else None,
            "last_loss": losses[-1] if losses else None,
            "mean_loss": (sum(losses) / len(losses)) if losses else None,
            "min_loss": min(losses) if losses else None,
            "max_loss": max(losses) if losses else None,
            "losses": losses,
        },
        "run": {
            "calibration": calibration,
            "parameters": {
                "preserve_n_experts": args.preserve_n_experts,
                "ranking_metric": args.ranking_metric,
                "bias_steps": args.bias_steps,
                "block_size": args.block_size,
                "seed": args.seed,
                "batch_size": 1,
                "num_workers": args.num_workers,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "train_router": args.train_router,
                "attention_backend": "sdpa",
            },
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
            },
            "timing_seconds": {
                "statistics_loading": statistics_ready - command_started,
                "model_loading": model_ready - statistics_ready,
                "pruning": pruning_done - model_ready,
                "calibration_data_preparation": data_ready - pruning_done,
                "bias_update": bias_done - data_ready,
                "total_before_serialization": bias_done - command_started,
            },
        },
    }
    serialization_started = time.perf_counter()
    output_dir = save_step_overlay(
        model,
        output_dir=args.output_dir,
        base_model_path=args.model_path,
        extra_manifest=extra_manifest,
    )
    serialization_done = time.perf_counter()
    manifest_path = output_dir / "step_overlay.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run"]["timing_seconds"].update(
        {
            "serialization": serialization_done - serialization_started,
            "total": serialization_done - command_started,
        }
    )
    manifest["run"]["cuda_devices"] = cuda_runtime_report()
    manifest["artifact_sizes_bytes"] = {
        path.name: path.stat().st_size
        for path in sorted(output_dir.glob("layer_*.safetensors"))
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "built",
                "output_dir": args.output_dir,
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


def run_config_command(args) -> None:
    """Run selection, replacement, recovery, and save from one strict JSON spec."""

    spec = ExperimentSpec.load(args.config)
    require_complete_checkpoint(spec.base_model)
    statistics_path = (
        Path(spec.statistics_dir).resolve() if spec.statistics_dir else None
    )
    source_overlay_path = (
        Path(spec.source_overlay_dir).resolve() if spec.source_overlay_dir else None
    )
    output_path = Path(spec.output_dir)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite experiment output directory: {output_path}"
        )

    recorder = ExperimentRunRecorder(spec.run_dir, spec.to_dict())
    phase = "statistics"
    command_started = time.perf_counter()
    try:
        statistics = None
        source_manifest = None
        if statistics_path is not None:
            statistics = StepStatistics.load(statistics_path)
            plan = build_selection_plan(spec, statistics)
            recorder.write_artifact(
                "ranking.json",
                {"importance": plan["importance"], "scores": plan["scores"]},
            )
            recorder.write_artifact(
                "selection.json",
                {key: value for key, value in plan.items() if key != "scores"},
            )
        else:
            source_manifest_path = source_overlay_path / "step_overlay.json"
            source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
            if source_manifest.get("format_version") != 1:
                raise ValueError("source_overlay_dir must contain a v1 STEP overlay")
            if Path(source_manifest.get("base_model_path", "")).resolve() != Path(
                spec.base_model
            ).resolve():
                raise ValueError("source_overlay_dir was built from a different base model")
            if int(source_manifest.get("bias_update", {}).get("steps", 0)) != 0:
                raise ValueError("source_overlay_dir must have mean biases before recovery")
            keep_ids = {
                layer: metadata["keep_ids"]
                for layer, metadata in source_manifest["layers"].items()
            }
            requested_keep = spec.budget.get("preserve_n_experts")
            if spec.budget.get("name") != "fixed_per_layer" or any(
                len(ids) != requested_keep for ids in keep_ids.values()
            ):
                raise ValueError("Source overlay keep IDs do not match the fixed budget")
            recorder.write_artifact(
                "selection.json",
                {
                    "source_overlay_dir": str(source_overlay_path),
                    "source_manifest_sha256": sha256_file(source_manifest_path),
                    "keep_ids": keep_ids,
                    "budget": dict(spec.budget),
                    "replacement": dict(spec.replacement),
                },
            )
        recorder.update("running", "model_loading")
        phase = "model_loading"
        model = load_model(spec.base_model, attention_backend="sdpa")
        model_ready = time.perf_counter()
        reset_cuda_peaks()

        phase = "replacement"
        if source_overlay_path is not None:
            load_step_overlay(model, source_overlay_path)
            pruning_manifest = dict(source_manifest.get("pruning", {}))
        else:
            keep_ids_by_layer = {
                int(layer): [int(expert) for expert in experts]
                for layer, experts in plan["keep_ids"].items()
            }
            pruning_manifest = apply_pruning_plan(
                model,
                statistics,
                keep_ids_by_layer,
                importance_method=plan["importance"]["method_id"],
                budget=plan["budget"],
                selector=plan["selector"],
            )
        replacement_name = spec.replacement.get("name", "mean_output_bias")
        replacement_modes = {
            "quantum_mean_offset": "pqc",
            "frozen_quantum_mean_offset": "frozen_pqc",
            "fixed_classical_mean_offset": "fixed_classical",
            "classical_latent_mean_offset": "classical_latent",
        }
        if replacement_name in replacement_modes:
            apply_generated_bias(
                model,
                num_qubits=int(spec.replacement.get("num_qubits", 8)),
                depth=int(spec.replacement.get("depth", 2)),
                seed=int(spec.replacement.get("seed", 42)),
                mode=replacement_modes[replacement_name],
                ansatz=spec.replacement.get("ansatz", "ry_rz_cz"),
            )
            pruning_manifest["replacement"] = dict(spec.replacement)
        elif replacement_name in {
            "grouped_quantum_mean_offset", "observable_quantum_mean_offset"
        }:
            apply_structured_generated_bias(
                model,
                mode=("grouped_pqc" if replacement_name == "grouped_quantum_mean_offset" else "observable_pqc"),
                num_qubits=int(spec.replacement.get("num_qubits", 8)),
                depth=int(spec.replacement.get("depth", 2)),
                seed=int(spec.replacement.get("seed", 42)),
                ansatz=spec.replacement.get("ansatz", "ry_rz_cz"),
                num_groups=(
                    None if spec.replacement.get("num_groups") is None
                    else int(spec.replacement["num_groups"])
                ),
                grouping=spec.replacement.get("grouping", "balanced_mean_cosine"),
                pauli_max_weight=int(spec.replacement.get("pauli_max_weight", 3)),
                pauli_weight_rule=spec.replacement.get("pauli_weight_rule", "at_most"),
                encoder_hidden=int(spec.replacement.get("encoder_hidden", 32)),
                coefficient_rank=int(spec.replacement.get("coefficient_rank", 16)),
            )
            pruning_manifest["replacement"] = dict(spec.replacement)
        replacement_done = time.perf_counter()
        recorder.update("running", "recovery")

        phase = "recovery"
        recovery_summary = {
            "method": "none",
            "steps": 0,
            "losses": [],
            "dataset_recipe": None,
        }
        if spec.recovery.method != "none":
            recipe = DatasetRecipe.load(spec.recovery.dataset_recipe)
            tokenizer = AutoTokenizer.from_pretrained(
                spec.base_model,
                trust_remote_code=False,
                local_files_only=True,
                use_fast=True,
            )
            dataloader = build_recovery_dataloader(
                recipe,
                tokenizer,
                block_size=spec.recovery.block_size,
                max_steps=spec.recovery.blocks_per_epoch or spec.recovery.max_steps,
                batch_size=spec.recovery.batch_size,
                num_workers=spec.recovery.num_workers,
            )
            validation_records: list[dict] = []
            live_losses: list[float] = []

            def record_validation(step: int, training_loss: float | None) -> None:
                if not spec.recovery.validation_file:
                    return
                was_training = model.training
                try:
                    model.eval()
                    metrics = evaluate_perplexity(
                        model,
                        tokenizer=tokenizer,
                        data_file=spec.recovery.validation_file,
                        block_size=spec.recovery.block_size,
                        max_blocks=spec.recovery.validation_max_blocks,
                    )
                    checkpoint_dir = None
                    previous_best = (
                        min(validation_records, key=lambda record: (record["metrics"]["mean_loss"], record["step"]))
                        if validation_records else None
                    )
                    is_new_best = previous_best is None or metrics["mean_loss"] < previous_best["metrics"]["mean_loss"]
                    save_intermediate = (
                        0 < step < spec.recovery.max_steps
                        and source_overlay_path is not None
                        and (spec.recovery.validation_checkpoint_policy == "all" or is_new_best)
                    )
                    if save_intermediate:
                        checkpoint_dir = Path(spec.run_dir) / "checkpoints" / f"step_{step:04d}"
                        save_step_overlay(
                            model,
                            output_dir=checkpoint_dir,
                            base_model_path=spec.base_model,
                            source_overlay_dir=source_overlay_path,
                            extra_manifest={"recovery": {"steps": step, "monitor_checkpoint": True}},
                        )
                        if (
                            spec.recovery.validation_checkpoint_policy == "best"
                            and previous_best is not None
                            and previous_best.get("checkpoint_dir")
                        ):
                            shutil.rmtree(previous_best["checkpoint_dir"])
                    record = {
                        "step": step,
                        "training_loss": training_loss,
                        "validation_file": spec.recovery.validation_file,
                        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
                        "metrics": metrics,
                    }
                    validation_records.append(record)
                    recorder.write_artifact("validation.json", {"records": validation_records})
                finally:
                    model.train(was_training)

            if spec.recovery.validation_file:
                record_validation(0, None)

            def on_recovery_step(step: int, training_loss: float) -> None:
                live_losses.append(training_loss)
                if step % 128 == 0 or step == spec.recovery.max_steps:
                    trailing = [
                        sum(live_losses[max(0, index - 99):index + 1])
                        / min(index + 1, 100)
                        for index in range(len(live_losses))
                    ]
                    recorder.write_artifact(
                        "training_progress.json",
                        {"step": step, "losses": live_losses, "smoothed_losses": trailing},
                    )
                if spec.recovery.validation_file and (
                    step % spec.recovery.validation_every == 0
                    or step == spec.recovery.max_steps
                ):
                    record_validation(step, training_loss)

            recovery_result = train_recovery(
                model,
                dataloader,
                RecoveryConfig(
                    max_steps=spec.recovery.max_steps,
                    learning_rate=spec.recovery.learning_rate,
                    weight_decay=spec.recovery.weight_decay,
                    objective=spec.recovery.method,
                    trainable_parameters=spec.recovery.trainable_parameters,
                    gradient_clip_norm=spec.recovery.gradient_clip_norm,
                ),
                on_step=on_recovery_step,
            )
            recovery_summary = recovery_result.summary()
            recovery_summary["method"] = spec.recovery.method
            recovery_summary["dataset_recipe"] = recipe.to_dict()
            recovery_summary["model_parameter_count"] = sum(
                parameter.numel() for parameter in model.parameters()
            )
            if validation_records:
                recovery_summary["validation"] = validation_records
            recorder.write_artifact("recovery.json", recovery_summary)
        recovery_done = time.perf_counter()

        phase = "serialization"
        recorder.update("running", phase)
        statistics_files = (
            {
                name: {
                    "path": str(statistics_path / name),
                    "sha256": sha256_file(statistics_path / name),
                    "size_bytes": (statistics_path / name).stat().st_size,
                }
                for name in ("step_stats.json", "step_stats.safetensors")
            }
            if statistics_path is not None
            else None
        )
        extra_manifest = {
            "experiment": {
                "experiment_id": spec.experiment_id,
                "schema_version": spec.schema_version,
                "configuration_sha256": configuration_sha256(spec.to_dict()),
                "evaluation_profile": spec.evaluation_profile,
            },
            "statistics_dir": str(statistics_path) if statistics_path else None,
            "statistics_files": statistics_files,
            "source_overlay_dir": (
                str(source_overlay_path) if source_overlay_path else None
            ),
            "pruning": pruning_manifest,
            "recovery": recovery_summary,
            "run": {
                "parameters": spec.to_dict(),
                "versions": {
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "cuda": torch.version.cuda,
                },
                "timing_seconds": {
                    "statistics_and_planning": model_ready - command_started,
                    "replacement": replacement_done - model_ready,
                    "recovery": recovery_done - replacement_done,
                },
            },
        }
        serialization_started = time.perf_counter()
        output_dir = save_step_overlay(
            model,
            output_dir=output_path,
            base_model_path=spec.base_model,
            extra_manifest=extra_manifest,
            source_overlay_dir=source_overlay_path,
        )
        serialization_done = time.perf_counter()
        manifest_path = output_dir / "step_overlay.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["run"]["timing_seconds"].update(
            {
                "serialization": serialization_done - serialization_started,
                "total": serialization_done - command_started,
            }
        )
        manifest["run"]["cuda_devices"] = cuda_runtime_report()
        manifest["artifact_sizes_bytes"] = {
            path.name: path.stat().st_size
            for path in sorted(output_dir.glob("layer_*.safetensors"))
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        summary = {
            "status": "completed",
            "experiment_id": spec.experiment_id,
            "output_dir": str(output_dir.resolve()),
            "manifest": str(manifest_path.resolve()),
            "evaluation_profile": spec.evaluation_profile,
            "evaluation_status": "not_run",
        }
        recorder.write_artifact("summary.json", summary)
        recorder.update(
            "completed",
            "serialization",
            **{key: value for key, value in summary.items() if key != "status"},
        )
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        recorder.update("failed", phase, error=repr(exc))
        raise


def validate_command(args) -> None:
    """Load a saved overlay and run one deterministic labeled forward pass."""

    require_complete_checkpoint(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True, use_fast=True
    )
    dataloader = build_calibration_dataloader(
        data_file=args.calibration_file,
        tokenizer=tokenizer,
        block_size=args.block_size,
        max_steps=1,
        seed=args.seed,
        batch_size=1,
        num_workers=args.num_workers,
    )
    model = load_model(args.model_path, attention_backend="sdpa")
    overlay_manifest = None
    if args.overlay_dir:
        overlay_manifest = load_step_overlay(model, args.overlay_dir)
    reset_cuda_peaks()
    model.eval()
    batch = next(iter(dataloader))
    input_device = model.get_input_embeddings().weight.device
    prepared = {key: value.to(input_device) for key, value in batch.items()}
    started = time.perf_counter()
    with torch.no_grad():
        output = model(**prepared, use_cache=False, return_dict=True)
    elapsed = time.perf_counter() - started
    loss = float(output.loss.detach().cpu())
    logits_finite = bool(torch.isfinite(output.logits).all().item())
    if overlay_manifest:
        retained_counts = sorted(
            {layer["retained_experts"] for layer in overlay_manifest["layers"].values()}
        )
        layer_count = len(overlay_manifest["layers"])
        overlay_dir = str(Path(args.overlay_dir).resolve())
    else:
        retained_counts = [int(model.config.n_routed_experts)]
        layer_count = int(model.config.num_hidden_layers) - int(
            getattr(model.config, "first_k_dense_replace", 1)
        )
        overlay_dir = None
    report = {
        "status": "validated",
        "variant": "overlay" if overlay_manifest else "base",
        "overlay_dir": overlay_dir,
        "layers": layer_count,
        "retained_experts_per_layer": retained_counts,
        "block_size": args.block_size,
        "seed": args.seed,
        "loss": loss,
        "perplexity": math.exp(min(loss, 50.0)),
        "logits_finite": logits_finite,
        "forward_seconds": elapsed,
        "cuda_devices": cuda_runtime_report(),
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


def ppl_command(args) -> None:
    """Evaluate base or overlay model perplexity on a local text dataset."""

    require_complete_checkpoint(args.model_path)
    data_path = Path(args.evaluation_file).resolve()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True, use_fast=True
    )
    model = load_model(args.model_path, attention_backend="sdpa")
    overlay_manifest = None
    if args.overlay_dir:
        overlay_manifest = load_step_overlay(model, args.overlay_dir)
    reset_cuda_peaks()
    with NvidiaSmiSampler(args.gpu_sample_interval) as gpu_monitor:
        metrics = evaluate_perplexity(
            model,
            tokenizer=tokenizer,
            data_file=data_path,
            block_size=args.block_size,
            max_blocks=args.max_blocks,
        )
    report = {
        "status": "evaluated",
        "metric": "perplexity",
        "variant": "overlay" if overlay_manifest else "base",
        "model_path": str(Path(args.model_path).resolve()),
        "overlay_dir": (
            str(Path(args.overlay_dir).resolve()) if args.overlay_dir else None
        ),
        "evaluation_file": {
            "path": str(data_path),
            "size_bytes": data_path.stat().st_size,
            "sha256": sha256_file(data_path),
        },
        "metrics": metrics,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "cuda_devices": cuda_runtime_report(),
        "multi_gpu": gpu_monitor.summary(),
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


def benchmark_command(args) -> None:
    """Evaluate base or overlay models with the pinned STEP lm-eval suite."""

    from .benchmark import evaluate_lm_harness

    require_complete_checkpoint(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True, use_fast=True
    )
    model = load_model(args.model_path, attention_backend="sdpa")
    overlay_manifest = None
    if args.overlay_dir:
        overlay_manifest = load_step_overlay(model, args.overlay_dir)
    reset_cuda_peaks()
    with NvidiaSmiSampler(args.gpu_sample_interval) as gpu_monitor:
        evaluation = evaluate_lm_harness(
            model,
            tokenizer,
            task_patterns=args.tasks,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_gen_toks=args.max_gen_toks,
            num_fewshot=args.num_fewshot,
            limit=args.limit,
        )
    report = {
        "status": "evaluated",
        "metric": "lm-eval",
        "variant": "overlay" if overlay_manifest else "base",
        "model_path": str(Path(args.model_path).resolve()),
        "overlay_dir": (
            str(Path(args.overlay_dir).resolve()) if args.overlay_dir else None
        ),
        "evaluation": evaluation,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "cuda_devices": cuda_runtime_report(),
        "multi_gpu": gpu_monitor.summary(),
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    print(json.dumps(report, indent=2, default=str))


def ceval_command(args) -> None:
    """Evaluate base or overlay models on the pinned C-Eval test split."""

    from .benchmark import evaluate_ceval

    require_complete_checkpoint(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True, use_fast=True
    )
    model = load_model(args.model_path, attention_backend="sdpa")
    overlay_manifest = None
    if args.overlay_dir:
        overlay_manifest = load_step_overlay(model, args.overlay_dir)
    reset_cuda_peaks()
    with NvidiaSmiSampler(args.gpu_sample_interval) as gpu_monitor:
        evaluation = evaluate_ceval(
            model,
            tokenizer,
            batch_size=args.batch_size,
            max_length=args.max_length,
            num_fewshot=args.num_fewshot,
            limit_per_subject=args.limit_per_subject,
        )
    report = {
        "status": "evaluated",
        "metric": "ceval",
        "variant": "overlay" if overlay_manifest else "base",
        "model_path": str(Path(args.model_path).resolve()),
        "overlay_dir": (
            str(Path(args.overlay_dir).resolve()) if args.overlay_dir else None
        ),
        "evaluation": evaluation,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "cuda_devices": cuda_runtime_report(),
        "multi_gpu": gpu_monitor.summary(),
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    print(json.dumps(report, indent=2, default=str))


def gsm8k_command(args) -> None:
    """Evaluate base or overlay models with the fixed GSM8K protocol."""

    from .benchmark import evaluate_gsm8k

    require_complete_checkpoint(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, local_files_only=True, use_fast=True
    )
    model = load_model(args.model_path, attention_backend="sdpa")
    overlay_manifest = None
    if args.overlay_dir:
        overlay_manifest = load_step_overlay(model, args.overlay_dir)
    reset_cuda_peaks()
    with NvidiaSmiSampler(args.gpu_sample_interval) as gpu_monitor:
        evaluation = evaluate_gsm8k(
            model,
            tokenizer,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
            num_fewshot=args.num_fewshot,
            limit=args.limit,
        )
    report = {
        "status": "evaluated",
        "metric": "gsm8k",
        "variant": "overlay" if overlay_manifest else "base",
        "model_path": str(Path(args.model_path).resolve()),
        "overlay_dir": (
            str(Path(args.overlay_dir).resolve()) if args.overlay_dir else None
        ),
        "evaluation": evaluation,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "cuda_devices": cuda_runtime_report(),
        "multi_gpu": gpu_monitor.summary(),
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    print(json.dumps(report, indent=2, default=str))


def performance_command(args) -> None:
    """Benchmark fixed-shape generation with end-to-end multi-GPU accounting."""

    require_complete_checkpoint(args.model_path)
    trace_sampler = NvidiaSmiSampler(args.gpu_sample_interval).start()
    overlay_manifest = None
    try:
        trace_sampler.mark_phase("before_model_load")
        model = load_model(args.model_path, attention_backend="sdpa")
        synchronize_all_cuda()
        trace_sampler.mark_phase("model_load_complete")
        if args.overlay_dir:
            trace_sampler.mark_phase("overlay_load_start")
            overlay_manifest = load_step_overlay(model, args.overlay_dir)
            synchronize_all_cuda()
            trace_sampler.mark_phase("overlay_load_complete_before_gc")

        collected_objects = gc.collect()
        synchronize_all_cuda()
        trace_sampler.mark_phase(
            "garbage_collection_complete",
            collected_objects=collected_objects,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        synchronize_all_cuda()
        trace_sampler.mark_phase("cuda_empty_cache_complete")

        reset_cuda_peaks()
        trace_sampler.mark_phase("benchmark_matrix_start")
        performance = benchmark_generation_matrix(
            model,
            input_lengths=args.input_lengths,
            batch_sizes=args.batch_sizes,
            output_length=args.output_length,
            warmup_runs=args.warmup_runs,
            repeats=args.repeats,
            gpu_sample_interval=args.gpu_sample_interval,
            trace_sampler=trace_sampler,
        )
        trace_sampler.mark_phase("benchmark_matrix_complete")
    finally:
        trace_sampler.stop()

    memory_trace = trace_sampler.trace()
    report = {
        "status": "evaluated",
        "metric": "generation-performance",
        "variant": "overlay" if overlay_manifest else "base",
        "model_path": str(Path(args.model_path).resolve()),
        "overlay_dir": (
            str(Path(args.overlay_dir).resolve()) if args.overlay_dir else None
        ),
        "performance": performance,
        "memory_trace": memory_trace,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
    }
    if args.memory_trace_csv:
        report["memory_trace_files"] = write_memory_trace_csv(
            memory_trace, args.memory_trace_csv
        )
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    print(json.dumps(report, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="STEP for GLM-4.7-Flash")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect config and download completeness without loading weights",
    )
    inspect_parser.add_argument("--model-path", required=True)
    inspect_parser.set_defaults(func=inspect_command)

    collect_parser = subparsers.add_parser(
        "collect", help="Collect critical-token STEP statistics"
    )
    collect_parser.add_argument("--model-path", required=True)
    collect_parser.add_argument("--calibration-file", required=True)
    collect_parser.add_argument("--output-dir", required=True)
    collect_parser.add_argument("--max-steps", type=int, default=128)
    collect_parser.add_argument("--block-size", type=int, default=2048)
    collect_parser.add_argument("--tau", type=float, default=0.5)
    collect_parser.add_argument("--seed", type=int, default=42)
    collect_parser.add_argument("--num-workers", type=int, default=2)
    collect_parser.set_defaults(func=collect_command)

    build_parser_ = subparsers.add_parser(
        "build", help="Apply STEP pruning, update biases, and save a compact overlay"
    )
    build_parser_.add_argument("--model-path", required=True)
    build_parser_.add_argument("--statistics-dir", required=True)
    build_parser_.add_argument("--calibration-file")
    build_parser_.add_argument("--output-dir", required=True)
    build_parser_.add_argument(
        "--preserve-n-experts", type=int, choices=[32, 48], required=True
    )
    build_parser_.add_argument(
        "--ranking-metric", choices=available_scorers(), default="step"
    )
    build_parser_.add_argument("--bias-steps", type=int, default=128)
    build_parser_.add_argument("--block-size", type=int, default=2048)
    build_parser_.add_argument("--seed", type=int, default=42)
    build_parser_.add_argument("--num-workers", type=int, default=2)
    build_parser_.add_argument("--learning-rate", type=float, default=1e-4)
    build_parser_.add_argument("--weight-decay", type=float, default=0.1)
    build_parser_.add_argument(
        "--train-router",
        action="store_true",
        help="Also update router gates (off by default for paper-faithful bias-only tuning)",
    )
    build_parser_.set_defaults(func=build_command)

    run_config_parser = subparsers.add_parser(
        "run-config",
        help="Run selection, replacement, recovery, and overlay save from JSON",
    )
    run_config_parser.add_argument("--config", required=True)
    run_config_parser.set_defaults(func=run_config_command)

    validate_parser = subparsers.add_parser(
        "validate", help="Load a STEP overlay and run one labeled forward pass"
    )
    validate_parser.add_argument("--model-path", required=True)
    validate_parser.add_argument("--overlay-dir")
    validate_parser.add_argument("--calibration-file", required=True)
    validate_parser.add_argument("--block-size", type=int, default=256)
    validate_parser.add_argument("--seed", type=int, default=42)
    validate_parser.add_argument("--num-workers", type=int, default=0)
    validate_parser.add_argument("--output-json")
    validate_parser.set_defaults(func=validate_command)

    ppl_parser = subparsers.add_parser(
        "ppl",
        help="Evaluate WikiText-style perplexity for the base model or an overlay",
    )
    ppl_parser.add_argument("--model-path", required=True)
    ppl_parser.add_argument("--overlay-dir")
    ppl_parser.add_argument("--evaluation-file", required=True)
    ppl_parser.add_argument("--block-size", type=int, default=2048)
    ppl_parser.add_argument(
        "--max-blocks",
        type=int,
        default=0,
        help="0 evaluates every available block",
    )
    ppl_parser.add_argument("--output-json")
    ppl_parser.add_argument("--gpu-sample-interval", type=float, default=0.5)
    ppl_parser.set_defaults(func=ppl_command)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Evaluate MMLU/HellaSwag/BoolQ/GSM8K with lm-eval 0.3.0"
    )
    benchmark_parser.add_argument("--model-path", required=True)
    benchmark_parser.add_argument("--overlay-dir")
    benchmark_parser.add_argument(
        "--tasks",
        nargs="+",
        default=["hendrycksTest*", "hellaswag", "boolq", "gsm8k"],
    )
    benchmark_parser.add_argument("--batch-size", type=int, default=1)
    benchmark_parser.add_argument("--max-length", type=int, default=2048)
    benchmark_parser.add_argument("--max-gen-toks", type=int, default=256)
    benchmark_parser.add_argument("--num-fewshot", type=int, default=0)
    benchmark_parser.add_argument(
        "--limit", type=int, help="Per-task sample limit for smoke tests only"
    )
    benchmark_parser.add_argument("--output-json")
    benchmark_parser.add_argument("--gpu-sample-interval", type=float, default=0.5)
    benchmark_parser.set_defaults(func=benchmark_command)

    ceval_parser = subparsers.add_parser(
        "ceval", help="Evaluate all 52 C-Eval subjects with a fixed 5-shot protocol"
    )
    ceval_parser.add_argument("--model-path", required=True)
    ceval_parser.add_argument("--overlay-dir")
    ceval_parser.add_argument("--batch-size", type=int, default=16)
    ceval_parser.add_argument("--max-length", type=int, default=2048)
    ceval_parser.add_argument("--num-fewshot", type=int, default=5)
    ceval_parser.add_argument(
        "--limit-per-subject", type=int, help="Smoke-test limit; omit for full test"
    )
    ceval_parser.add_argument("--output-json")
    ceval_parser.add_argument("--gpu-sample-interval", type=float, default=0.5)
    ceval_parser.set_defaults(func=ceval_command)

    gsm8k_parser = subparsers.add_parser(
        "gsm8k", help="Evaluate GSM8K with fixed few-shot greedy generation"
    )
    gsm8k_parser.add_argument("--model-path", required=True)
    gsm8k_parser.add_argument("--overlay-dir")
    gsm8k_parser.add_argument("--batch-size", type=int, default=4)
    gsm8k_parser.add_argument("--max-length", type=int, default=2048)
    gsm8k_parser.add_argument("--max-new-tokens", type=int, default=256)
    gsm8k_parser.add_argument("--num-fewshot", type=int, default=5)
    gsm8k_parser.add_argument("--limit", type=int, help="Smoke-test limit")
    gsm8k_parser.add_argument("--output-json")
    gsm8k_parser.add_argument("--gpu-sample-interval", type=float, default=0.5)
    gsm8k_parser.set_defaults(func=gsm8k_command)

    performance_parser = subparsers.add_parser(
        "performance",
        help="Measure fixed-shape prefill/decode latency, global throughput, and per-GPU telemetry",
    )
    performance_parser.add_argument("--model-path", required=True)
    performance_parser.add_argument("--overlay-dir")
    performance_parser.add_argument(
        "--input-lengths", nargs="+", type=int, default=[512, 2048]
    )
    performance_parser.add_argument(
        "--batch-sizes", nargs="+", type=int, default=[1, 4, 8]
    )
    performance_parser.add_argument("--output-length", type=int, default=128)
    performance_parser.add_argument("--warmup-runs", type=int, default=1)
    performance_parser.add_argument("--repeats", type=int, default=3)
    performance_parser.add_argument("--gpu-sample-interval", type=float, default=0.2)
    performance_parser.add_argument(
        "--memory-trace-csv",
        help="Write chart-ready raw samples here and phase markers beside it",
    )
    performance_parser.add_argument("--output-json")
    performance_parser.set_defaults(func=performance_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "build" and args.bias_steps > 0 and not args.calibration_file:
        raise ValueError("--calibration-file is required when --bias-steps > 0")
    args.func(args)


if __name__ == "__main__":
    main()
