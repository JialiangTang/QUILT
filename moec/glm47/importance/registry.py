"""Registry for built-in and future expert-importance methods."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from .activation import ContributionScorer, OutputVarianceScorer, StepProductScorer
from .base import ImportanceScorer
from .composite import RankFusionScorer
from .routing import FrequencyScorer, RoutingMassScorer


ScorerFactory = Callable[[Mapping[str, object]], ImportanceScorer]


def _without_options(cls):
    def factory(options: Mapping[str, object]) -> ImportanceScorer:
        if options:
            raise ValueError(
                f"Importance method {cls.method_id!r} accepts no options: {dict(options)}"
            )
        return cls()

    return factory


_SCORERS: dict[str, ScorerFactory] = {
    "frequency_critical": _without_options(FrequencyScorer),
    "frequency_all": lambda options: _frequency_all(options),
    "routing_mass": _without_options(RoutingMassScorer),
    "contribution": _without_options(ContributionScorer),
    "step_product": _without_options(StepProductScorer),
    "output_variance": _without_options(OutputVarianceScorer),
}

_ALIASES = {
    "frequency": "frequency_critical",
    "step": "step_product",
}


def _frequency_all(options: Mapping[str, object]) -> ImportanceScorer:
    if options:
        raise ValueError(f"frequency_all accepts no options: {dict(options)}")
    return FrequencyScorer(require_all_tokens=True)


def register_scorer(name: str, factory: ScorerFactory) -> None:
    """Register one scorer without changing the experiment runner."""

    if not name or name in _ALIASES or name in _SCORERS:
        raise ValueError(
            f"Importance scorer name is empty or already registered: {name!r}"
        )
    _SCORERS[name] = factory


def available_scorers(include_aliases: bool = True) -> list[str]:
    names = set(_SCORERS)
    names.add("rank_fusion")
    if include_aliases:
        names.update(_ALIASES)
    return sorted(names)


def create_scorer(
    name: str,
    options: Mapping[str, object] | None = None,
) -> ImportanceScorer:
    options = dict(options or {})
    canonical = _ALIASES.get(name, name)
    if canonical == "rank_fusion":
        raw_components = options.pop(
            "components", ["frequency_critical", "contribution"]
        )
        raw_weights = options.pop("weights", None)
        if options:
            raise ValueError(f"Unknown rank_fusion options: {sorted(options)}")
        if not isinstance(raw_components, list) or not raw_components:
            raise ValueError("rank_fusion components must be a non-empty list")
        components = {
            component: create_scorer(component) for component in raw_components
        }
        if raw_weights is None:
            weights = {component: 1.0 for component in raw_components}
        elif isinstance(raw_weights, Mapping):
            weights = {str(key): float(value) for key, value in raw_weights.items()}
        else:
            raise ValueError("rank_fusion weights must be an object keyed by component")
        return RankFusionScorer(components=components, weights=weights)
    try:
        factory = _SCORERS[canonical]
    except KeyError as exc:
        raise ValueError(
            f"Unknown importance method {name!r}; available: {available_scorers()}"
        ) from exc
    return factory(options)


def score_statistics(
    statistics,
    method: str,
    options: Mapping[str, object] | None = None,
):
    return create_scorer(method, options).score(statistics)
