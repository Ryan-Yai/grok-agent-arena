"""Datatypes shared by the loader, evaluator, router, and report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from grok_agent_arena.errors import ConfigError


@dataclass(frozen=True)
class Contract:
    """What a successful model reply must satisfy.

    A task uses a JSON Schema, a list of required fields, or both.
    Both checks run when both are set.
    """

    json_schema: dict[str, Any] | None = None
    required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    category: str
    difficulty: str
    prompt: str
    system: str | None = None
    temperature: float = 0.0
    contract: Contract = field(default_factory=Contract)


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    tasks: tuple[Task, ...]


@dataclass(frozen=True)
class Completion:
    """One model reply.

    ``latency_source`` is ``scripted`` for the offline simulator and
    ``measured`` when the provider timed a real HTTP call. Token fields
    with ``usage_estimated`` came from a character heuristic because the
    API omitted usage.
    """

    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    latency_source: str
    usage_estimated: bool = False
    finish_reason: str = "stop"


@dataclass(frozen=True)
class ValidationOutcome:
    parsed: bool
    valid: bool
    field_coverage: float
    failure_reason: str | None


@dataclass(frozen=True)
class TrialResult:
    task_id: str
    task_title: str
    category: str
    difficulty: str
    model: str
    latency_ms: float
    latency_source: str
    prompt_tokens: int
    completion_tokens: int
    usage_estimated: bool
    estimated_cost_usd: float
    price_is_default: bool
    parsed: bool
    schema_valid: bool
    field_coverage: float
    passed: bool
    failure_reason: str | None
    error: str | None
    response_text: str


@dataclass(frozen=True)
class Aggregate:
    """Means for one model on a set of trials.

    Pass rate counts every trial, including provider errors. Cost and
    latency means use only calls that returned a completion. A model
    whose calls all failed has ``None`` for those means and cannot be
    scored on cost or latency.
    """

    model: str
    category: str | None
    trials: int
    passed: int
    pass_rate: float
    mean_field_coverage: float
    mean_latency_ms: float | None
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None
    mean_cost_usd: float | None
    total_cost_usd: float


@dataclass(frozen=True)
class Weights:
    quality: float
    cost: float
    latency: float

    def normalized(self) -> Weights:
        """Scale the three weights so they sum to 1.

        Negative weights are rejected. A caller can pass 60, 25, and 15,
        or 0.60, 0.25, and 0.15, and get the same policy.
        """

        values = (self.quality, self.cost, self.latency)
        if any(value < 0 for value in values):
            raise ConfigError("weights must be non-negative")
        total = sum(values)
        if total == 0:
            raise ConfigError("at least one weight must be positive")
        return Weights(self.quality / total, self.cost / total, self.latency / total)


@dataclass(frozen=True)
class Constraints:
    min_pass_rate: float | None = None
    max_mean_cost_usd: float | None = None
    max_mean_latency_ms: float | None = None


@dataclass(frozen=True)
class ModelScore:
    model: str
    score: float
    quality_score: float
    cost_score: float
    latency_score: float
    pass_rate: float
    mean_cost_usd: float
    mean_latency_ms: float


@dataclass(frozen=True)
class RouteDecision:
    chosen: str
    score: float
    weights: Weights
    scores: tuple[ModelScore, ...]
    rejected: tuple[dict[str, object], ...]
    category: str | None
    preset: str | None
