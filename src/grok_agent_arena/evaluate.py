"""Run every model on every task and aggregate the trials.

Chat calls spend their time waiting on a network, so the runner uses a
thread pool. One failed call is recorded and the rest of the batch
continues. The offline simulator returns immediately; its latency field is
the scripted value, not the time the thread spent.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from grok_agent_arena.errors import ConfigError, ProviderError
from grok_agent_arena.models import Aggregate, Completion, Task, TrialResult
from grok_agent_arena.pricing import PriceTable
from grok_agent_arena.providers import ChatProvider
from grok_agent_arena.validate import validate_output


@dataclass(frozen=True)
class Evaluation:
    trials: tuple[TrialResult, ...]
    wall_time_ms: float
    workers: int


def evaluate(
    *,
    tasks: list[Task] | tuple[Task, ...],
    models: list[str],
    provider: ChatProvider,
    prices: PriceTable,
    workers: int = 8,
) -> Evaluation:
    if workers < 1:
        raise ConfigError("workers must be at least 1")
    if not tasks:
        raise ConfigError("evaluation needs at least one task")
    if not models:
        raise ConfigError("evaluation needs at least one model")
    if len(set(models)) != len(models):
        raise ConfigError("model list contains duplicates")
    jobs = [(model, task) for task in tasks for model in models]
    pool_size = min(workers, len(jobs))
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        futures = [pool.submit(run_trial, provider, model, task, prices) for model, task in jobs]
        trials = [future.result() for future in futures]
    wall_time_ms = (time.perf_counter() - started) * 1000
    order = {
        (task.id, model): (task_index, model_index)
        for task_index, task in enumerate(tasks)
        for model_index, model in enumerate(models)
    }
    trials.sort(key=lambda trial: order[(trial.task_id, trial.model)])
    return Evaluation(trials=tuple(trials), wall_time_ms=wall_time_ms, workers=pool_size)


def run_trial(
    provider: ChatProvider,
    model: str,
    task: Task,
    prices: PriceTable,
) -> TrialResult:
    messages: list[dict[str, str]] = []
    if task.system:
        messages.append({"role": "system", "content": task.system})
    messages.append({"role": "user", "content": task.prompt})
    started = time.perf_counter()
    try:
        completion = provider.complete(
            model=model,
            messages=messages,
            temperature=task.temperature,
            task_id=task.id,
        )
    except ProviderError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return _failed_call(task, model, latency_ms=latency_ms, error=str(exc))
    _check_completion(completion, model)
    outcome = validate_output(completion.text, task.contract)
    cost, used_default = prices.estimate(
        model, completion.prompt_tokens, completion.completion_tokens
    )
    return TrialResult(
        task_id=task.id,
        task_title=task.title,
        category=task.category,
        difficulty=task.difficulty,
        model=model,
        latency_ms=completion.latency_ms,
        latency_source=completion.latency_source,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        usage_estimated=completion.usage_estimated,
        estimated_cost_usd=cost,
        price_is_default=used_default,
        parsed=outcome.parsed,
        schema_valid=outcome.valid,
        field_coverage=outcome.field_coverage,
        passed=outcome.valid,
        failure_reason=outcome.failure_reason,
        error=None,
        response_text=completion.text,
    )


def aggregate(
    trials: list[TrialResult] | tuple[TrialResult, ...],
    models: list[str],
    category: str | None = None,
) -> list[Aggregate]:
    """Build one row per model that has trials in ``category``.

    Pass rate uses every trial. Cost and latency means skip provider
    errors so a failed HTTP call is not treated as a free, instant success.
    """

    selected = [trial for trial in trials if category is None or trial.category == category]
    grouped: dict[str, list[TrialResult]] = {model: [] for model in models}
    for trial in selected:
        grouped.setdefault(trial.model, []).append(trial)
    rows: list[Aggregate] = []
    for model in models:
        group = grouped.get(model, [])
        if not group:
            continue
        measured = [trial for trial in group if trial.error is None]
        passed = sum(1 for trial in group if trial.passed)
        count = len(group)
        if measured:
            mean_latency = sum(trial.latency_ms for trial in measured) / len(measured)
            mean_prompt = sum(trial.prompt_tokens for trial in measured) / len(measured)
            mean_completion = sum(trial.completion_tokens for trial in measured) / len(measured)
            mean_cost = sum(trial.estimated_cost_usd for trial in measured) / len(measured)
        else:
            mean_latency = None
            mean_prompt = None
            mean_completion = None
            mean_cost = None
        rows.append(
            Aggregate(
                model=model,
                category=category,
                trials=count,
                passed=passed,
                pass_rate=passed / count,
                mean_field_coverage=sum(trial.field_coverage for trial in group) / count,
                mean_latency_ms=mean_latency,
                mean_prompt_tokens=mean_prompt,
                mean_completion_tokens=mean_completion,
                mean_cost_usd=mean_cost,
                total_cost_usd=sum(trial.estimated_cost_usd for trial in group),
            )
        )
    return rows


def _failed_call(task: Task, model: str, *, latency_ms: float, error: str) -> TrialResult:
    return TrialResult(
        task_id=task.id,
        task_title=task.title,
        category=task.category,
        difficulty=task.difficulty,
        model=model,
        latency_ms=latency_ms,
        latency_source="measured",
        prompt_tokens=0,
        completion_tokens=0,
        usage_estimated=False,
        estimated_cost_usd=0.0,
        price_is_default=False,
        parsed=False,
        schema_valid=False,
        field_coverage=0.0,
        passed=False,
        failure_reason=None,
        error=error,
        response_text="",
    )


def _check_completion(completion: Completion, model: str) -> None:
    if completion.model != model:
        raise ProviderError(f"provider returned model {completion.model!r} for a {model!r} call")
    if completion.latency_source not in {"scripted", "measured"}:
        raise ProviderError(f"unknown latency source {completion.latency_source!r}")
    if completion.latency_ms < 0:
        raise ProviderError("latency must be non-negative")
    if completion.prompt_tokens < 0 or completion.completion_tokens < 0:
        raise ProviderError("token counts must be non-negative")
