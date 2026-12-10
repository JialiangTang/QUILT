"""Versioned local-data recipes and deterministic weighted mixing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..data import build_calibration_dataloader
from ..paths import resolve_config_path


@dataclass(frozen=True)
class DatasetSource:
    source_id: str
    path: str
    weight: float = 1.0
    sha256: str | None = None
    domain: str | None = None
    language: str | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "DatasetSource":
        allowed = {"source_id", "path", "weight", "sha256", "domain", "language"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown dataset source fields: {sorted(unknown)}")
        result = cls(**raw)
        if not result.source_id:
            raise ValueError("Dataset source_id cannot be empty")
        if result.weight <= 0:
            raise ValueError(
                f"Dataset source {result.source_id!r} weight must be positive"
            )
        if not Path(result.path).is_file():
            raise FileNotFoundError(result.path)
        return result


@dataclass(frozen=True)
class DatasetRecipe:
    recipe_id: str
    version: int
    sources: tuple[DatasetSource, ...]
    seed: int = 42

    @classmethod
    def from_dict(cls, raw: dict) -> "DatasetRecipe":
        allowed = {"recipe_id", "version", "sources", "seed"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown dataset recipe fields: {sorted(unknown)}")
        sources = tuple(
            DatasetSource.from_dict(item) for item in raw.get("sources", [])
        )
        result = cls(
            recipe_id=str(raw.get("recipe_id", "")),
            version=int(raw.get("version", 1)),
            sources=sources,
            seed=int(raw.get("seed", 42)),
        )
        if not result.recipe_id:
            raise ValueError("Dataset recipe_id cannot be empty")
        if result.version < 1:
            raise ValueError("Dataset recipe version must be positive")
        if not result.sources:
            raise ValueError("Dataset recipe must contain at least one source")
        if len({source.source_id for source in result.sources}) != len(result.sources):
            raise ValueError("Dataset source_id values must be unique")
        return result

    @classmethod
    def load(cls, path: str | Path) -> "DatasetRecipe":
        recipe_path = Path(path).expanduser().resolve()
        raw = json.loads(recipe_path.read_text(encoding="utf-8"))
        sources = []
        for item in raw.get("sources", []):
            source = dict(item)
            if "path" in source:
                source["path"] = resolve_config_path(
                    source["path"], base_dir=recipe_path.parent
                )
            sources.append(source)
        raw["sources"] = sources
        return cls.from_dict(raw)

    def to_dict(self) -> dict:
        return asdict(self)


class WeightedRoundRobinLoader:
    """Deterministically mix fixed-size batches according to source weights."""

    def __init__(self, loaders: list, weights: list[float], max_steps: int) -> None:
        if not loaders or len(loaders) != len(weights):
            raise ValueError("Loaders and weights must be non-empty and aligned")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.loaders = loaders
        self.weights = [float(weight) for weight in weights]
        self.max_steps = int(max_steps)
        self.schedule = weighted_schedule(self.weights, self.max_steps)

    def __len__(self) -> int:
        return self.max_steps

    def __iter__(self):
        iterators = [iter(loader) for loader in self.loaders]
        for selected in self.schedule:
            try:
                batch = next(iterators[selected])
            except StopIteration:
                iterators[selected] = iter(self.loaders[selected])
                batch = next(iterators[selected])
            yield batch


def weighted_schedule(weights: list[float], max_steps: int) -> list[int]:
    if not weights or any(float(weight) <= 0 for weight in weights):
        raise ValueError("Mixing weights must be non-empty and positive")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    clean_weights = [float(weight) for weight in weights]
    credits = [0.0] * len(clean_weights)
    total_weight = sum(clean_weights)
    schedule: list[int] = []
    for _ in range(max_steps):
        for index, weight in enumerate(clean_weights):
            credits[index] += weight
        selected = max(range(len(credits)), key=lambda index: (credits[index], -index))
        credits[selected] -= total_weight
        schedule.append(selected)
    return schedule


def build_recovery_dataloader(
    recipe: DatasetRecipe,
    tokenizer,
    *,
    block_size: int,
    max_steps: int,
    batch_size: int = 1,
    num_workers: int = 2,
):
    weights = [source.weight for source in recipe.sources]
    schedule = weighted_schedule(weights, max_steps)
    required_steps = [schedule.count(index) for index in range(len(recipe.sources))]
    loaders = [
        build_calibration_dataloader(
            data_file=source.path,
            tokenizer=tokenizer,
            block_size=block_size,
            max_steps=max(required_steps[index], 1),
            seed=recipe.seed + index,
            batch_size=batch_size,
            num_workers=num_workers,
            allow_short=True,
        )
        for index, source in enumerate(recipe.sources)
    ]
    if len(loaders) == 1:
        return loaders[0]
    return WeightedRoundRobinLoader(
        loaders=loaders,
        weights=weights,
        max_steps=max_steps,
    )
