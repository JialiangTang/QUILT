"""Strict JSON schema for one pruning and recovery experiment."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..paths import resolve_config_path


def _reject_unknown(raw: dict, allowed: set[str], label: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")


@dataclass(frozen=True)
class ImportanceSpec:
    name: str = "step_product"
    options: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict) -> "ImportanceSpec":
        _reject_unknown(raw, {"name", "options"}, "importance")
        result = cls(
            name=str(raw.get("name", "step_product")),
            options=dict(raw.get("options", {})),
        )
        if not result.name:
            raise ValueError("importance.name cannot be empty")
        return result


@dataclass(frozen=True)
class RecoverySpec:
    method: str = "none"
    dataset_recipe: str | None = None
    max_steps: int = 0
    blocks_per_epoch: int | None = None
    block_size: int = 2048
    batch_size: int = 1
    num_workers: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    trainable_parameters: str = "bias"
    gradient_clip_norm: float | None = None
    validation_file: str | None = None
    validation_every: int = 0
    validation_max_blocks: int = 0
    validation_checkpoint_policy: str = "all"

    @classmethod
    def from_dict(cls, raw: dict) -> "RecoverySpec":
        allowed = {
            "method",
            "dataset_recipe",
            "max_steps",
            "blocks_per_epoch",
            "block_size",
            "batch_size",
            "num_workers",
            "learning_rate",
            "weight_decay",
            "trainable_parameters",
            "gradient_clip_norm",
            "validation_file",
            "validation_every",
            "validation_max_blocks",
            "validation_checkpoint_policy",
        }
        _reject_unknown(raw, allowed, "recovery")
        result = cls(**raw)
        if result.method not in {"none", "lm"}:
            raise ValueError("recovery.method must currently be 'none' or 'lm'")
        if result.method == "none":
            if result.max_steps != 0:
                raise ValueError("recovery.max_steps must be 0 when method is 'none'")
        else:
            if not result.dataset_recipe:
                raise ValueError("recovery.dataset_recipe is required for recovery")
            if result.max_steps <= 0:
                raise ValueError("recovery.max_steps must be positive for recovery")
        if result.blocks_per_epoch is not None:
            if result.method == "none" or not 0 < result.blocks_per_epoch <= result.max_steps:
                raise ValueError("recovery.blocks_per_epoch must be within training steps")
            if result.max_steps % result.blocks_per_epoch:
                raise ValueError("recovery.max_steps must contain whole training epochs")
        if result.block_size <= 0 or result.batch_size <= 0:
            raise ValueError("Recovery block_size and batch_size must be positive")
        if result.num_workers < 0:
            raise ValueError("Recovery num_workers cannot be negative")
        if result.validation_every < 0 or result.validation_max_blocks < 0:
            raise ValueError("Recovery validation_every and validation_max_blocks cannot be negative")
        if result.validation_checkpoint_policy not in {"all", "best"}:
            raise ValueError("Recovery validation_checkpoint_policy must be 'all' or 'best'")
        if bool(result.validation_file) != bool(result.validation_every):
            raise ValueError("Recovery validation_file and validation_every must be set together")
        if result.validation_file and not Path(result.validation_file).is_file():
            raise FileNotFoundError(result.validation_file)
        return result


@dataclass(frozen=True)
class ExperimentSpec:
    schema_version: int
    experiment_id: str
    base_model: str
    statistics_dir: str | None
    source_overlay_dir: str | None
    run_dir: str
    output_dir: str
    importance: ImportanceSpec
    budget: dict
    selector: dict
    replacement: dict
    recovery: RecoverySpec
    evaluation_profile: str | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentSpec":
        allowed = {
            "schema_version",
            "experiment_id",
            "base_model",
            "statistics_dir",
            "source_overlay_dir",
            "run_dir",
            "output_dir",
            "importance",
            "budget",
            "selector",
            "replacement",
            "recovery",
            "evaluation_profile",
        }
        _reject_unknown(raw, allowed, "experiment")
        required = {
            "schema_version",
            "experiment_id",
            "base_model",
            "run_dir",
            "output_dir",
            "budget",
        }
        missing = required - set(raw)
        if missing:
            raise ValueError(f"Missing experiment fields: {sorted(missing)}")
        result = cls(
            schema_version=int(raw["schema_version"]),
            experiment_id=str(raw["experiment_id"]),
            base_model=str(raw["base_model"]),
            statistics_dir=(
                None if raw.get("statistics_dir") is None else str(raw["statistics_dir"])
            ),
            source_overlay_dir=(
                None
                if raw.get("source_overlay_dir") is None
                else str(raw["source_overlay_dir"])
            ),
            run_dir=str(raw["run_dir"]),
            output_dir=str(raw["output_dir"]),
            importance=ImportanceSpec.from_dict(dict(raw.get("importance", {}))),
            budget=dict(raw["budget"]),
            selector=dict(
                raw.get("selector", {"name": "topk", "tie_break": "expert_id"})
            ),
            replacement=dict(raw.get("replacement", {"name": "mean_output_bias"})),
            recovery=RecoverySpec.from_dict(dict(raw.get("recovery", {}))),
            evaluation_profile=(
                None
                if raw.get("evaluation_profile") is None
                else str(raw["evaluation_profile"])
            ),
        )
        result.validate()
        return result

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentSpec":
        config_path = Path(path).expanduser().resolve()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        for field_name in (
            "base_model", "statistics_dir", "source_overlay_dir", "run_dir", "output_dir"
        ):
            if raw.get(field_name):
                raw[field_name] = resolve_config_path(
                    raw[field_name], base_dir=config_path.parent
                )

        recovery = dict(raw.get("recovery", {}))
        if recovery.get("dataset_recipe"):
            recovery["dataset_recipe"] = resolve_config_path(
                recovery["dataset_recipe"], base_dir=config_path.parent
            )
            raw["recovery"] = recovery
        if recovery.get("validation_file"):
            recovery["validation_file"] = resolve_config_path(
                recovery["validation_file"], base_dir=config_path.parent
            )
            raw["recovery"] = recovery
        return cls.from_dict(raw)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError(
                f"Unsupported experiment schema_version: {self.schema_version}"
            )
        if not self.experiment_id:
            raise ValueError("experiment_id cannot be empty")
        if any(character.isspace() for character in self.experiment_id):
            raise ValueError("experiment_id cannot contain whitespace")
        paths = [self.base_model, self.run_dir, self.output_dir]
        if any(not path for path in paths):
            raise ValueError("Experiment paths cannot be empty")
        if bool(self.statistics_dir) == bool(self.source_overlay_dir):
            raise ValueError(
                "Exactly one of statistics_dir and source_overlay_dir is required"
            )
        if self.selector.get("name", "topk") != "topk":
            raise ValueError("The first architecture stage supports selector 'topk'")
        replacement_name = self.replacement.get("name", "mean_output_bias")
        generator_policies = {
            "quantum_mean_offset": "pqc_dense",
            "frozen_quantum_mean_offset": "fixed_pqc_dense",
            "fixed_classical_mean_offset": "fixed_classical_dense",
            "classical_latent_mean_offset": "classical_latent_dense",
        }
        structured_policies = {
            "grouped_quantum_mean_offset": "grouped_pqc_dense",
            "observable_quantum_mean_offset": "observable_pqc_dense",
        }
        if replacement_name not in {"mean_output_bias", *generator_policies, *structured_policies}:
            raise ValueError(f"Unsupported replacement policy: {replacement_name!r}")
        if replacement_name in generator_policies:
            unknown = set(self.replacement) - {"name", "num_qubits", "depth", "seed", "ansatz"}
            if unknown:
                raise ValueError(f"Unknown generated replacement fields: {sorted(unknown)}")
            if not 3 <= int(self.replacement.get("num_qubits", 8)) <= 12:
                raise ValueError("replacement.num_qubits must be in [3, 12]")
            if int(self.replacement.get("depth", 2)) < 1:
                raise ValueError("replacement.depth must be positive")
            from ..replacement.quantum import ANSATZ_OPTIONS
            if self.replacement.get("ansatz", "ry_rz_cz") not in ANSATZ_OPTIONS:
                raise ValueError("Unsupported replacement.ansatz")
            if self.recovery.method != "none" and (
                self.recovery.trainable_parameters != generator_policies[replacement_name]
            ):
                raise ValueError(
                    "Generated replacement and recovery.trainable_parameters disagree"
                )
        elif replacement_name in structured_policies:
            common = {"name", "num_qubits", "depth", "seed", "num_groups", "grouping", "ansatz"}
            observable = {"encoder_hidden", "coefficient_rank", "pauli_max_weight", "pauli_weight_rule"}
            allowed = common | (observable if replacement_name == "observable_quantum_mean_offset" else set())
            unknown = set(self.replacement) - allowed
            if unknown:
                raise ValueError(f"Unknown structured replacement fields: {sorted(unknown)}")
            num_qubits = int(self.replacement.get("num_qubits", 8))
            if not 3 <= num_qubits <= (8 if replacement_name == "observable_quantum_mean_offset" else 12):
                raise ValueError("replacement.num_qubits is outside the supported range")
            if int(self.replacement.get("depth", 2)) < 1:
                raise ValueError("replacement.depth must be positive")
            from ..replacement.quantum import ANSATZ_OPTIONS
            if self.replacement.get("ansatz", "ry_rz_cz") not in ANSATZ_OPTIONS:
                raise ValueError("Unsupported replacement.ansatz")
            groups = self.replacement.get("num_groups")
            if replacement_name == "grouped_quantum_mean_offset" and groups is None:
                raise ValueError("Grouped PQC requires replacement.num_groups")
            if groups is not None and int(groups) < 1:
                raise ValueError("replacement.num_groups must be positive")
            if self.replacement.get("grouping", "balanced_mean_cosine") != "balanced_mean_cosine":
                raise ValueError("Unsupported replacement.grouping")
            if replacement_name == "observable_quantum_mean_offset":
                if int(self.replacement.get("encoder_hidden", 32)) < 1:
                    raise ValueError("replacement.encoder_hidden must be positive")
                if int(self.replacement.get("coefficient_rank", 16)) < 1:
                    raise ValueError("replacement.coefficient_rank must be positive")
                weight = int(self.replacement.get("pauli_max_weight", 3))
                if not 1 <= weight <= num_qubits:
                    raise ValueError("replacement.pauli_max_weight must be within num_qubits")
                if self.replacement.get("pauli_weight_rule", "at_most") not in {"at_most", "exact"}:
                    raise ValueError("replacement.pauli_weight_rule must be 'at_most' or 'exact'")
                from ..replacement.pauli_observable import MAX_PAULI_TERMS, pauli_term_count

                terms = pauli_term_count(
                    num_qubits, weight,
                    self.replacement.get("pauli_weight_rule", "at_most"),
                )
                if terms > MAX_PAULI_TERMS:
                    raise ValueError("replacement Pauli basis exceeds the supported term limit")
            allowed_policies = {
                structured_policies[replacement_name],
                structured_policies[replacement_name] + "_router",
            }
            if self.recovery.method != "none" and (
                self.recovery.trainable_parameters not in allowed_policies
            ):
                raise ValueError("Structured replacement and recovery.trainable_parameters disagree")
        elif self.recovery.method != "none" and self.recovery.trainable_parameters not in {
            "bias", "bias_router"
        }:
            raise ValueError("Mean-output replacement requires direct bias parameters")

    def to_dict(self) -> dict:
        return asdict(self)
