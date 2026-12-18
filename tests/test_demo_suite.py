import pytest

from grok_agent_arena.errors import ConfigError
from grok_agent_arena.evaluate import aggregate, evaluate
from grok_agent_arena.load import (
    load_bundled_prices,
    load_bundled_scripts,
    load_bundled_suite,
    load_suite,
)
from grok_agent_arena.providers import SimulatorProvider
from grok_agent_arena.route import PRESETS, rank_models


def run_demo():
    suite = load_bundled_suite()
    scripts = load_bundled_scripts()
    prices = load_bundled_prices()
    models = list(scripts.model_order)
    scripts.require(models, suite.tasks)
    evaluation = evaluate(
        tasks=suite.tasks,
        models=models,
        provider=SimulatorProvider(scripts),
        prices=prices,
        workers=8,
    )
    return suite, models, evaluation


def test_bundled_suite_has_the_scripted_outcomes():
    suite, models, evaluation = run_demo()
    assert models == ["grok-4", "grok-4-fast", "grok-3-mini"]
    assert [task.category for task in suite.tasks] == [
        "extraction",
        "classification",
        "policy",
        "planning",
        "planning",
        "planning",
    ]
    by_key = {(trial.model, trial.task_id): trial for trial in evaluation.trials}
    assert all(by_key[("grok-4", task.id)].passed for task in suite.tasks)
    assert by_key[("grok-4", "ticket-extract")].latency_ms == 1680
    assert by_key[("grok-4", "ticket-extract")].latency_source == "scripted"

    fenced = by_key[("grok-4-fast", "ticket-extract")]
    assert fenced.passed
    assert fenced.response_text.startswith("```json")
    preamble = by_key[("grok-3-mini", "incident-triage")]
    assert preamble.passed
    assert preamble.response_text.startswith("Triage result:")

    fast_lisbon = by_key[("grok-4-fast", "lisbon-itinerary")]
    assert fast_lisbon.parsed and not fast_lisbon.passed
    assert fast_lisbon.field_coverage == 1
    assert "number" in (fast_lisbon.failure_reason or "")

    mini_refund = by_key[("grok-3-mini", "refund-policy")]
    assert mini_refund.parsed and not mini_refund.passed
    assert mini_refund.field_coverage == pytest.approx(0.75)
    assert "policy_clause" in (mini_refund.failure_reason or "")

    mini_lisbon = by_key[("grok-3-mini", "lisbon-itinerary")]
    assert not mini_lisbon.parsed
    assert mini_lisbon.failure_reason == "response is not JSON"

    mini_trace = by_key[("grok-3-mini", "runbook-trace")]
    assert mini_trace.parsed and not mini_trace.passed
    assert "evidence" in (mini_trace.failure_reason or "")

    scripted_total = sum(trial.latency_ms for trial in evaluation.trials)
    assert evaluation.wall_time_ms < scripted_total / 4


def test_routing_presets_and_categories():
    _suite, models, evaluation = run_demo()
    overall = aggregate(evaluation.trials, models)

    def choose(preset: str, category: str | None = None):
        rows = aggregate(evaluation.trials, models, category) if category else overall
        return rank_models(rows, PRESETS[preset], category=category, preset=preset).chosen

    assert choose("balanced") == "grok-4-fast"
    assert choose("quality") == "grok-4"
    assert choose("frugal") == "grok-3-mini"
    assert choose("balanced", "extraction") == "grok-3-mini"
    assert choose("balanced", "policy") == "grok-4-fast"
    assert choose("balanced", "classification") == "grok-3-mini"

    rates = {row.model: row.pass_rate for row in overall}
    assert rates == {"grok-4": 1, "grok-4-fast": 5 / 6, "grok-3-mini": 0.5}


def test_running_the_suite_twice_matches():
    _suite, _models, first = run_demo()
    _suite, _models, second = run_demo()
    assert first.trials == second.trials


def test_duplicate_task_ids_and_missing_scripts_are_rejected():
    with pytest.raises(ConfigError, match="duplicate"):
        load_suite(
            {
                "name": "dup",
                "description": "dup",
                "tasks": [
                    {
                        "id": "same",
                        "title": "One",
                        "category": "extraction",
                        "difficulty": "easy",
                        "prompt": "a",
                        "required_fields": ["ok"],
                    },
                    {
                        "id": "same",
                        "title": "Two",
                        "category": "extraction",
                        "difficulty": "easy",
                        "prompt": "b",
                        "required_fields": ["ok"],
                    },
                ],
            }
        )
    scripts = load_bundled_scripts()
    suite = load_bundled_suite()
    with pytest.raises(ConfigError, match="missing scripted"):
        scripts.require(["grok-4", "not-a-model"], suite.tasks)
