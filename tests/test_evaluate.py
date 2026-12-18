import threading
import time

from grok_agent_arena.errors import ProviderError
from grok_agent_arena.evaluate import aggregate, evaluate
from grok_agent_arena.models import Completion, Contract, Task
from grok_agent_arena.pricing import price_table_from_mapping


def _task(task_id: str) -> Task:
    return Task(
        id=task_id,
        title=task_id,
        category="demo",
        difficulty="easy",
        prompt=f"do {task_id}",
        contract=Contract(required_fields=("ok",)),
    )


def _ok(model: str, latency_ms: float = 25) -> Completion:
    return Completion(
        model=model,
        text='{"ok": true}',
        prompt_tokens=1_000,
        completion_tokens=1_000,
        latency_ms=latency_ms,
        latency_source="measured",
    )


class SleepProvider:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.max_seen = 0
        self._current = 0

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        task_id: str | None = None,
    ) -> Completion:
        del messages, temperature, task_id
        with self._lock:
            self._current += 1
            self.max_seen = max(self.max_seen, self._current)
        try:
            time.sleep(0.05)
        finally:
            with self._lock:
                self._current -= 1
        return _ok(model)


class FlakyProvider:
    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        task_id: str | None = None,
    ) -> Completion:
        del messages, temperature
        if model == "bad" or task_id == "second":
            raise ProviderError("gateway down")
        return _ok(model, latency_ms=40)


def _prices():
    return price_table_from_mapping(
        {
            "models": {},
            "default": {"input_per_million": 1.0, "output_per_million": 1.0},
        }
    )


def test_tasks_run_concurrently():
    provider = SleepProvider()
    tasks = [_task(name) for name in ("a", "b", "c", "d")]
    started = time.perf_counter()
    evaluation = evaluate(
        tasks=tasks,
        models=["solo"],
        provider=provider,
        prices=_prices(),
        workers=4,
    )
    elapsed = time.perf_counter() - started
    assert provider.max_seen >= 2
    assert elapsed < 0.18
    assert evaluation.workers == 4
    assert [trial.task_id for trial in evaluation.trials] == ["a", "b", "c", "d"]
    assert all(trial.passed for trial in evaluation.trials)


def test_one_provider_error_does_not_cancel_the_batch_or_cheapen_cost():
    evaluation = evaluate(
        tasks=[_task("first"), _task("second")],
        models=["good"],
        provider=FlakyProvider(),
        prices=_prices(),
        workers=2,
    )
    by_task = {trial.task_id: trial for trial in evaluation.trials}
    assert by_task["first"].passed
    assert by_task["first"].estimated_cost_usd == 0.002
    assert by_task["second"].passed is False
    assert by_task["second"].error == "gateway down"
    assert by_task["second"].latency_source == "measured"
    rows = aggregate(evaluation.trials, ["good"])
    assert rows[0].pass_rate == 0.5
    assert rows[0].mean_cost_usd == 0.002
    assert rows[0].mean_latency_ms == 40
    assert rows[0].total_cost_usd == 0.002


def test_a_model_that_always_errors_has_no_cost_mean():
    evaluation = evaluate(
        tasks=[_task("only")],
        models=["bad", "good"],
        provider=FlakyProvider(),
        prices=_prices(),
        workers=2,
    )
    rows = {row.model: row for row in aggregate(evaluation.trials, ["bad", "good"])}
    assert rows["bad"].pass_rate == 0
    assert rows["bad"].mean_cost_usd is None
    assert rows["good"].pass_rate == 1
    assert [trial.model for trial in evaluation.trials] == ["bad", "good"]
