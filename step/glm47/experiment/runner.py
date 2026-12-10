"""Stage-oriented experiment planning and durable run-state recording."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..importance import create_scorer
from ..selection import TopKExpertSelector, create_budget_allocator
from .identity import configuration_sha256


def build_selection_plan(spec, statistics) -> dict:
    scorer = create_scorer(spec.importance.name, spec.importance.options)
    scores = scorer.score(statistics)
    allocator = create_budget_allocator(spec.budget)
    budgets = allocator.allocate(scores)
    selector = TopKExpertSelector()
    keep_ids = selector.select(scores, budgets)
    return {
        "importance": {
            "requested_name": spec.importance.name,
            "method_id": scorer.method_id,
            "options": spec.importance.options,
        },
        "budget": dict(spec.budget),
        "selector": dict(spec.selector),
        "replacement": dict(spec.replacement),
        "scores": {
            str(layer): [float(value) for value in scores[layer].tolist()]
            for layer in sorted(scores)
        },
        "budgets": {str(layer): budgets[layer] for layer in sorted(budgets)},
        "keep_ids": {str(layer): keep_ids[layer] for layer in sorted(keep_ids)},
    }


class ExperimentRunRecorder:
    """Write immutable configuration plus explicit phase transitions."""

    def __init__(self, run_dir: str | Path, spec: dict) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.spec = spec
        self._write_json("experiment.json", spec)
        self._write_json(
            "state.json",
            {
                "status": "initialized",
                "phase": "configuration",
                "configuration_sha256": configuration_sha256(spec),
                "updated_at": self._timestamp(),
            },
        )

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _write_json(self, name: str, value: dict) -> None:
        path = self.run_dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(path)

    def write_artifact(self, name: str, value: dict) -> None:
        self._write_json(name, value)

    def update(self, status: str, phase: str, **details) -> None:
        self._write_json(
            "state.json",
            {
                "status": status,
                "phase": phase,
                "configuration_sha256": configuration_sha256(self.spec),
                "updated_at": self._timestamp(),
                **details,
            },
        )
