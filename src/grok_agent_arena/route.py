"""Pick a model from evaluation aggregates.

The score prefers a higher structured-output pass rate, a lower mean cost,
and a lower mean latency. Cost and latency are turned into scores by
dividing the best (lowest) value in the eligible set by each model's value,
so the cheapest model scores 1 on cost and the fastest scores 1 on latency.

Weights are normalized to sum to 1 before they are applied. Constraints
remove models first. Ratios are then computed only on whoever remains, so
dropping an expensive model does not keep distorting the cheaper ones.

Tie break, in order: higher score, higher pass rate, lower mean cost,
lower mean latency, then model id in ascending order.

A zero lowest cost cannot be used as a divisor. In that case every model
with cost 0 scores 1 on cost and every model with a positive cost scores 0.
The same rule applies to latency.
"""

from __future__ import annotations

from grok_agent_arena.errors import ConfigError, NoEligibleModelError
from grok_agent_arena.models import Aggregate, Constraints, ModelScore, RouteDecision, Weights

FORMULA = (
    "score(m) = w_quality * pass_rate(m)"
    " + w_cost * (lowest_cost / cost(m))"
    " + w_latency * (lowest_latency / latency(m))"
)

# Named policies a demo can switch between without inventing new numbers.
PRESETS: dict[str, Weights] = {
    "balanced": Weights(quality=0.60, cost=0.25, latency=0.15),
    "quality": Weights(quality=0.85, cost=0.10, latency=0.05),
    "frugal": Weights(quality=0.15, cost=0.70, latency=0.15),
}


def rank_models(
    aggregates: list[Aggregate],
    weights: Weights,
    constraints: Constraints | None = None,
    *,
    category: str | None = None,
    preset: str | None = None,
) -> RouteDecision:
    if not aggregates:
        raise ConfigError("routing needs at least one model aggregate")
    normalized = weights.normalized()
    rules = constraints or Constraints()
    eligible: list[Aggregate] = []
    rejected: list[dict[str, object]] = []
    for aggregate in aggregates:
        reasons = _reject_reasons(aggregate, rules)
        if reasons:
            rejected.append({"model": aggregate.model, "reasons": reasons})
        else:
            eligible.append(aggregate)
    if not eligible:
        raise NoEligibleModelError(rejected)
    cost_scores = ratio_scores([_required(item.mean_cost_usd, "cost") for item in eligible])
    latency_scores = ratio_scores([_required(item.mean_latency_ms, "latency") for item in eligible])
    scored: list[ModelScore] = []
    for aggregate, cost_score, latency_score in zip(
        eligible, cost_scores, latency_scores, strict=True
    ):
        quality = aggregate.pass_rate
        score = (
            normalized.quality * quality
            + normalized.cost * cost_score
            + normalized.latency * latency_score
        )
        scored.append(
            ModelScore(
                model=aggregate.model,
                score=score,
                quality_score=quality,
                cost_score=cost_score,
                latency_score=latency_score,
                pass_rate=aggregate.pass_rate,
                mean_cost_usd=_required(aggregate.mean_cost_usd, "cost"),
                mean_latency_ms=_required(aggregate.mean_latency_ms, "latency"),
            )
        )
    scored.sort(
        key=lambda item: (
            -item.score,
            -item.pass_rate,
            item.mean_cost_usd,
            item.mean_latency_ms,
            item.model,
        )
    )
    chosen = scored[0]
    return RouteDecision(
        chosen=chosen.model,
        score=chosen.score,
        weights=normalized,
        scores=tuple(scored),
        rejected=tuple(rejected),
        category=category,
        preset=preset,
    )


def ratio_scores(values: list[float]) -> list[float]:
    """Map lower-is-better numbers onto scores in ``[0, 1]``."""

    if not values:
        raise ConfigError("ratio scores need at least one value")
    if any(value < 0 for value in values):
        raise ConfigError("cost and latency must be non-negative")
    lowest = min(values)
    if lowest == 0:
        return [1.0 if value == 0 else 0.0 for value in values]
    return [lowest / value for value in values]


def _reject_reasons(aggregate: Aggregate, constraints: Constraints) -> list[str]:
    if aggregate.mean_cost_usd is None or aggregate.mean_latency_ms is None:
        return ["no successful call, so cost and latency are unknown"]
    reasons: list[str] = []
    if constraints.min_pass_rate is not None and aggregate.pass_rate < constraints.min_pass_rate:
        reasons.append(
            f"pass rate {aggregate.pass_rate:.3f} is below {constraints.min_pass_rate:.3f}"
        )
    if (
        constraints.max_mean_cost_usd is not None
        and aggregate.mean_cost_usd > constraints.max_mean_cost_usd
    ):
        limit = constraints.max_mean_cost_usd
        reasons.append(f"mean cost ${aggregate.mean_cost_usd:.6f} is above ${limit:.6f}")
    if (
        constraints.max_mean_latency_ms is not None
        and aggregate.mean_latency_ms > constraints.max_mean_latency_ms
    ):
        reasons.append(
            "mean latency "
            f"{aggregate.mean_latency_ms:.0f} ms is above {constraints.max_mean_latency_ms:.0f} ms"
        )
    return reasons


def _required(value: float | None, label: str) -> float:
    if value is None:
        raise ConfigError(f"{label} is missing for an eligible model")
    return value
