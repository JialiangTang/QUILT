"""Reproducible generation and multi-GPU performance measurements."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from collections import defaultdict
from typing import Iterable

import torch


NVIDIA_SMI_FIELDS = (
    "index",
    "uuid",
    "name",
    "memory.total",
    "memory.used",
    "utilization.gpu",
    "utilization.memory",
    "power.draw",
    "temperature.gpu",
)


def synchronize_all_cuda() -> None:
    """Synchronize every visible CUDA device before reading a wall clock."""

    if not torch.cuda.is_available():
        return
    for device_idx in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_idx)


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_values(values: Iterable[float]) -> dict[str, float | None]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"min": None, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "min": min(finite),
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "p95": _percentile(finite, 0.95),
        "max": max(finite),
    }


def _as_float(value: str) -> float | None:
    value = value.strip()
    if not value or value.lower() in {"n/a", "[n/a]", "not supported"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def query_nvidia_smi() -> list[dict]:
    """Read one physical-GPU sample without changing device state."""

    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(NVIDIA_SMI_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    rows = []
    for row in csv.reader(io.StringIO(completed.stdout)):
        if len(row) != len(NVIDIA_SMI_FIELDS):
            continue
        values = dict(zip(NVIDIA_SMI_FIELDS, (item.strip() for item in row)))
        rows.append(
            {
                "index": int(values["index"]),
                "uuid": values["uuid"],
                "name": values["name"],
                "memory_total_mib": _as_float(values["memory.total"]),
                "memory_used_mib": _as_float(values["memory.used"]),
                "gpu_utilization_percent": _as_float(values["utilization.gpu"]),
                "memory_utilization_percent": _as_float(values["utilization.memory"]),
                "power_draw_watts": _as_float(values["power.draw"]),
                "temperature_celsius": _as_float(values["temperature.gpu"]),
            }
        )
    return rows


def summarize_gpu_samples(samples: list[dict], duration_seconds: float) -> dict:
    """Aggregate physical-GPU samples and expose load imbalance explicitly."""

    by_device: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_device[int(sample["index"])].append(sample)

    per_gpu = []
    utilization_means = []
    aggregate_power = 0.0
    total_energy_wh = 0.0
    for device_idx in sorted(by_device):
        rows = by_device[device_idx]
        util = [
            row["gpu_utilization_percent"]
            for row in rows
            if row["gpu_utilization_percent"] is not None
        ]
        memory_util = [
            row["memory_utilization_percent"]
            for row in rows
            if row["memory_utilization_percent"] is not None
        ]
        memory_used = [
            row["memory_used_mib"] for row in rows if row["memory_used_mib"] is not None
        ]
        power = [
            row["power_draw_watts"]
            for row in rows
            if row["power_draw_watts"] is not None
        ]
        temperature = [
            row["temperature_celsius"]
            for row in rows
            if row["temperature_celsius"] is not None
        ]
        util_summary = summarize_values(util)
        power_summary = summarize_values(power)
        util_mean = util_summary["mean"]
        power_mean = power_summary["mean"]
        if util_mean is not None:
            utilization_means.append(float(util_mean))
        if power_mean is not None:
            aggregate_power += float(power_mean)
            total_energy_wh += float(power_mean) * duration_seconds / 3600.0
        per_gpu.append(
            {
                "index": device_idx,
                "uuid": rows[0]["uuid"],
                "name": rows[0]["name"],
                "sample_count": len(rows),
                "memory_total_mib": rows[0]["memory_total_mib"],
                "gpu_utilization_percent": util_summary,
                "memory_utilization_percent": summarize_values(memory_util),
                "memory_used_mib": summarize_values(memory_used),
                "power_draw_watts": power_summary,
                "temperature_celsius": summarize_values(temperature),
                "estimated_energy_wh": (
                    float(power_mean) * duration_seconds / 3600.0
                    if power_mean is not None
                    else None
                ),
            }
        )

    mean_util = statistics.fmean(utilization_means) if utilization_means else None
    util_std = (
        statistics.pstdev(utilization_means) if len(utilization_means) > 1 else 0.0
    )
    return {
        "duration_seconds": duration_seconds,
        "sample_count_total": len(samples),
        "device_count": len(per_gpu),
        "per_gpu": per_gpu,
        "aggregate": {
            "mean_gpu_utilization_percent": mean_util,
            "per_gpu_mean_utilization_range_pp": (
                max(utilization_means) - min(utilization_means)
                if utilization_means
                else None
            ),
            "per_gpu_mean_utilization_cv": (
                util_std / mean_util if mean_util not in (None, 0.0) else None
            ),
            "mean_total_power_watts": aggregate_power if per_gpu else None,
            "estimated_total_energy_wh": total_energy_wh if per_gpu else None,
        },
    }


class NvidiaSmiSampler:
    """Sample every physical GPU and retain a chart-ready process timeline."""

    def __init__(self, interval_seconds: float = 0.2) -> None:
        self.interval_seconds = float(interval_seconds)
        self.samples: list[dict] = []
        self.phases: list[dict] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._started_at_unix: float | None = None
        self._stopped_at: float | None = None

    def _sample_once(self) -> None:
        try:
            timestamp = time.time()
            elapsed = self.elapsed_seconds()
            for row in query_nvidia_smi():
                row["timestamp_unix"] = timestamp
                row["elapsed_seconds"] = elapsed
                device_idx = int(row["index"])
                if torch.cuda.is_available() and device_idx < torch.cuda.device_count():
                    row["torch_device_index"] = device_idx
                    row["torch_memory_allocated_mib"] = (
                        torch.cuda.memory_allocated(device_idx) / 2**20
                    )
                    row["torch_memory_reserved_mib"] = (
                        torch.cuda.memory_reserved(device_idx) / 2**20
                    )
                else:
                    row["torch_device_index"] = None
                    row["torch_memory_allocated_mib"] = None
                    row["torch_memory_reserved_mib"] = None
                with self._lock:
                    self.samples.append(row)
        except Exception as exc:  # monitoring must not abort an experiment
            message = f"{type(exc).__name__}: {exc}"
            if not self.errors or self.errors[-1] != message:
                self.errors.append(message)

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample_once()

    def start(self) -> "NvidiaSmiSampler":
        self._started_at = time.perf_counter()
        self._started_at_unix = time.time()
        if self.interval_seconds <= 0:
            self.errors.append("sampling disabled because interval_seconds <= 0")
            return self
        self._sample_once()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._started_at is None or self._stopped_at is not None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 2.0))
        if self.interval_seconds > 0:
            self._sample_once()
        self._stopped_at = time.perf_counter()

    def __enter__(self) -> "NvidiaSmiSampler":
        return self.start()

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.stop()

    def elapsed_seconds(self) -> float:
        """Return seconds since sampling started on the monotonic clock."""

        if self._started_at is None:
            return 0.0
        return max(0.0, time.perf_counter() - self._started_at)

    def mark_phase(self, name: str, **metadata) -> dict:
        """Record a phase boundary and an immediate memory sample."""

        if self._started_at is None:
            raise RuntimeError("Sampler must be started before recording phases")
        phase = {
            "name": str(name),
            "elapsed_seconds": self.elapsed_seconds(),
            "timestamp_unix": time.time(),
            "metadata": metadata,
            "torch_cuda": (
                [
                    {
                        "index": device_idx,
                        "memory_allocated_mib": torch.cuda.memory_allocated(device_idx)
                        / 2**20,
                        "memory_reserved_mib": torch.cuda.memory_reserved(device_idx)
                        / 2**20,
                    }
                    for device_idx in range(torch.cuda.device_count())
                ]
                if torch.cuda.is_available()
                else []
            ),
        }
        with self._lock:
            self.phases.append(phase)
        if self.interval_seconds > 0:
            self._sample_once()
        return phase

    def samples_between(self, started_at: float, stopped_at: float) -> list[dict]:
        """Copy samples inside one monotonic trace window."""

        with self._lock:
            return [
                dict(sample)
                for sample in self.samples
                if started_at <= float(sample["elapsed_seconds"]) <= stopped_at
            ]

    def summary_between(self, started_at: float, stopped_at: float) -> dict:
        duration = max(0.0, stopped_at - started_at)
        result = summarize_gpu_samples(
            self.samples_between(started_at, stopped_at), duration
        )
        result.update(
            {
                "available": bool(result["sample_count_total"]),
                "sampling_interval_seconds": self.interval_seconds,
                "errors": list(self.errors),
                "trace_window": {
                    "started_at_seconds": started_at,
                    "stopped_at_seconds": stopped_at,
                },
            }
        )
        return result

    def summary(self) -> dict:
        stopped_at = self._stopped_at or time.perf_counter()
        started_at = self._started_at or stopped_at
        duration = max(0.0, stopped_at - started_at)
        result = summarize_gpu_samples(self.samples, duration)
        result.update(
            {
                "available": bool(self.samples),
                "sampling_interval_seconds": self.interval_seconds,
                "errors": self.errors,
            }
        )
        return result

    def trace(self) -> dict:
        """Return raw samples and phase markers for plotting and audits."""

        stopped_at = self._stopped_at or time.perf_counter()
        started_at = self._started_at or stopped_at
        with self._lock:
            samples = [dict(sample) for sample in self.samples]
            phases = [dict(phase) for phase in self.phases]
        return {
            "schema_version": 1,
            "clock": "elapsed_seconds_since_sampler_start",
            "started_at_unix": self._started_at_unix,
            "duration_seconds": max(0.0, stopped_at - started_at),
            "sampling_interval_seconds": self.interval_seconds,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "samples": samples,
            "phases": phases,
            "errors": list(self.errors),
        }


def write_memory_trace_csv(trace: dict, output_path: str | Path) -> dict[str, str]:
    """Write sample and phase CSV files that can be plotted without JSON parsing."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    phase_path = output_path.with_name(f"{output_path.stem}.phases.csv")
    phases = sorted(trace.get("phases", []), key=lambda row: row["elapsed_seconds"])
    samples = sorted(
        trace.get("samples", []),
        key=lambda row: (row["elapsed_seconds"], row["index"]),
    )

    sample_fields = [
        "elapsed_seconds",
        "timestamp_unix",
        "active_phase",
        "index",
        "uuid",
        "name",
        "memory_total_mib",
        "memory_used_mib",
        "torch_device_index",
        "torch_memory_allocated_mib",
        "torch_memory_reserved_mib",
        "gpu_utilization_percent",
        "memory_utilization_percent",
        "power_draw_watts",
        "temperature_celsius",
    ]
    phase_index = 0
    active_phase = "before_first_marker"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sample_fields)
        writer.writeheader()
        for sample in samples:
            while (
                phase_index < len(phases)
                and phases[phase_index]["elapsed_seconds"] <= sample["elapsed_seconds"]
            ):
                active_phase = phases[phase_index]["name"]
                phase_index += 1
            row = {field: sample.get(field) for field in sample_fields}
            row["active_phase"] = active_phase
            writer.writerow(row)

    phase_fields = [
        "elapsed_seconds",
        "timestamp_unix",
        "name",
        "metadata_json",
        "torch_cuda_json",
    ]
    with phase_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=phase_fields)
        writer.writeheader()
        for phase in phases:
            writer.writerow(
                {
                    "elapsed_seconds": phase["elapsed_seconds"],
                    "timestamp_unix": phase["timestamp_unix"],
                    "name": phase["name"],
                    "metadata_json": json.dumps(
                        phase.get("metadata", {}), sort_keys=True
                    ),
                    "torch_cuda_json": json.dumps(
                        phase.get("torch_cuda", []), sort_keys=True
                    ),
                }
            )
    return {"samples_csv": str(output_path), "phases_csv": str(phase_path)}


def model_device_map_summary(model) -> dict:
    raw_map = getattr(model, "hf_device_map", None) or {}
    normalized = {str(name): str(device) for name, device in raw_map.items()}
    module_counts: dict[str, int] = defaultdict(int)
    for device in normalized.values():
        module_counts[device] += 1
    cuda_devices = sorted(
        device
        for device in module_counts
        if device.isdigit() or device.startswith("cuda")
    )
    return {
        "parallelism_mode": (
            "accelerate_device_map_model_parallel"
            if len(cuda_devices) > 1
            else "single_device"
        ),
        "module_count_by_device": dict(sorted(module_counts.items())),
        "device_map": normalized,
    }


def model_cuda_device_indices(model) -> list[int]:
    """Return CUDA devices that actually hold model modules or parameters."""

    indices: set[int] = set()
    for device in (getattr(model, "hf_device_map", None) or {}).values():
        if isinstance(device, int):
            indices.add(device)
            continue
        value = str(device)
        if value.isdigit():
            indices.add(int(value))
        elif value.startswith("cuda:"):
            indices.add(int(value.split(":", 1)[1]))
    if not indices:
        for parameter in model.parameters():
            if parameter.device.type == "cuda":
                indices.add(int(parameter.device.index or 0))
    return sorted(indices)


def _make_deterministic_inputs(
    model, batch_size: int, input_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size <= 0 or input_length <= 0:
        raise ValueError("batch_size and input_length must be positive")
    vocab_size = int(model.config.vocab_size)
    if vocab_size < 16:
        raise ValueError(f"vocab_size is too small for the benchmark: {vocab_size}")
    input_device = model.get_input_embeddings().weight.device
    base = (torch.arange(input_length, dtype=torch.long) % (vocab_size - 8)) + 4
    input_ids = base.unsqueeze(0).repeat(batch_size, 1).to(input_device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


@torch.inference_mode()
def _generation_once(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_length: int
) -> dict:
    if output_length <= 0:
        raise ValueError("output_length must be positive")
    synchronize_all_cuda()
    started = time.perf_counter()
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
        return_dict=True,
    )
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past_key_values = outputs.past_key_values
    del outputs
    synchronize_all_cuda()
    first_token_at = time.perf_counter()

    current_attention_mask = attention_mask
    decode_started = first_token_at
    for _ in range(1, output_length):
        current_attention_mask = torch.cat(
            [
                current_attention_mask,
                torch.ones(
                    (current_attention_mask.shape[0], 1),
                    dtype=current_attention_mask.dtype,
                    device=current_attention_mask.device,
                ),
            ],
            dim=1,
        )
        outputs = model(
            input_ids=next_token,
            attention_mask=current_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values
        del outputs
    synchronize_all_cuda()
    finished = time.perf_counter()

    batch_size = int(input_ids.shape[0])
    input_length = int(input_ids.shape[1])
    prefill_seconds = first_token_at - started
    decode_seconds = finished - decode_started
    end_to_end_seconds = finished - started
    decode_steps = max(0, output_length - 1)
    return {
        "prefill_seconds": prefill_seconds,
        "time_to_first_token_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "end_to_end_seconds": end_to_end_seconds,
        "prefill_tokens_per_second_global": batch_size * input_length / prefill_seconds,
        "decode_tokens_per_second_global": (
            batch_size * decode_steps / decode_seconds if decode_steps else None
        ),
        "end_to_end_output_tokens_per_second_global": (
            batch_size * output_length / end_to_end_seconds
        ),
        "time_per_output_token_seconds": end_to_end_seconds / output_length,
        "time_per_decode_step_seconds": (
            decode_seconds / decode_steps if decode_steps else None
        ),
    }


def benchmark_generation_case(
    model,
    *,
    batch_size: int,
    input_length: int,
    output_length: int,
    warmup_runs: int,
    repeats: int,
    gpu_sample_interval: float,
    trace_sampler: NvidiaSmiSampler | None = None,
) -> dict:
    """Measure one fixed-shape greedy generation case across the whole model."""

    if warmup_runs < 0 or repeats <= 0:
        raise ValueError(
            "warmup_runs must be non-negative and repeats must be positive"
        )
    case_metadata = {
        "batch_size": batch_size,
        "input_length": input_length,
        "output_length": output_length,
    }
    if trace_sampler is not None:
        trace_sampler.mark_phase("case_prepare_start", **case_metadata)
    model.eval()
    input_ids, attention_mask = _make_deterministic_inputs(
        model, batch_size, input_length
    )
    if trace_sampler is not None:
        trace_sampler.mark_phase("warmup_start", **case_metadata)
    for _ in range(warmup_runs):
        _generation_once(model, input_ids, attention_mask, output_length)
    if trace_sampler is not None:
        trace_sampler.mark_phase("warmup_complete", **case_metadata)

    cuda_device_indices = model_cuda_device_indices(model)
    for device_idx in cuda_device_indices:
        torch.cuda.reset_peak_memory_stats(device_idx)
    measurements = []
    owns_sampler = trace_sampler is None
    sampler = trace_sampler or NvidiaSmiSampler(gpu_sample_interval).start()
    measurement_started = sampler.elapsed_seconds()
    sampler.mark_phase("measurement_start", **case_metadata)
    try:
        for repeat_idx in range(repeats):
            sampler.mark_phase("repeat_start", repeat_index=repeat_idx, **case_metadata)
            measurements.append(
                _generation_once(model, input_ids, attention_mask, output_length)
            )
            sampler.mark_phase(
                "repeat_complete", repeat_index=repeat_idx, **case_metadata
            )
    finally:
        measurement_stopped = sampler.elapsed_seconds()
        sampler.mark_phase("measurement_complete", **case_metadata)
        if owns_sampler:
            sampler.stop()

    metric_names = measurements[0].keys()
    metrics = {
        name: summarize_values(
            measurement[name]
            for measurement in measurements
            if measurement[name] is not None
        )
        for name in metric_names
    }
    cuda_devices = [
        {
            "index": device_idx,
            "name": torch.cuda.get_device_name(device_idx),
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device_idx),
            "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(device_idx),
        }
        for device_idx in cuda_device_indices
    ]
    return {
        "protocol": {
            "batch_size": batch_size,
            "input_length": input_length,
            "output_length": output_length,
            "warmup_runs": warmup_runs,
            "repeats": repeats,
            "decoding": "manual_greedy_fixed_length",
            "eos_stopping": False,
            "input_kind": "deterministic_synthetic_token_ids",
        },
        "metrics": metrics,
        "repeat_measurements": measurements,
        "multi_gpu": sampler.summary_between(measurement_started, measurement_stopped),
        "cuda_devices": cuda_devices,
    }


def benchmark_generation_matrix(
    model,
    *,
    input_lengths: Iterable[int],
    batch_sizes: Iterable[int],
    output_length: int,
    warmup_runs: int,
    repeats: int,
    gpu_sample_interval: float,
    trace_sampler: NvidiaSmiSampler | None = None,
) -> dict:
    cases = []
    for input_length in input_lengths:
        for batch_size in batch_sizes:
            cases.append(
                benchmark_generation_case(
                    model,
                    batch_size=int(batch_size),
                    input_length=int(input_length),
                    output_length=output_length,
                    warmup_runs=warmup_runs,
                    repeats=repeats,
                    gpu_sample_interval=gpu_sample_interval,
                    trace_sampler=trace_sampler,
                )
            )
    return {
        "aggregation_notes": {
            "throughput_scope": "global model throughput; never sum a per-GPU token rate",
            "latency_scope": "end-to-end wall clock with every visible CUDA device synchronized",
            "gpu_scope": "physical GPUs sampled independently with nvidia-smi",
            "energy_scope": "estimated from sampled board power over the timed repeats",
        },
        "model_parallelism": model_device_map_summary(model),
        "cases": cases,
    }
