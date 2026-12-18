"""Build a JSON report and write it next to the dashboard."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from grok_agent_arena import __version__
from grok_agent_arena.dashboard import render_dashboard
from grok_agent_arena.errors import ConfigError, NoEligibleModelError
from grok_agent_arena.evaluate import Evaluation, aggregate
from grok_agent_arena.models import Constraints, RouteDecision, Suite, TrialResult, Weights
from grok_agent_arena.pricing import PriceTable
from grok_agent_arena.route import FORMULA, PRESETS, rank_models

DISCLAIMER = (
    "Costs are estimates from the price table used for this run, not an invoice "
    "from xAI or any other provider. In an offline run, latency and token counts "
    "are scripted by the simulator. A pass means the reply satisfied the task's "
    "JSON contract, not that it was the best possible answer."
)


def build_report(
    *,
    suite: Suite,
    models: list[str],
    evaluation: Evaluation,
    prices: PriceTable,
    mode: str,
    command: str,
) -> dict[str, object]:
    if mode not in {"offline", "live"}:
        raise ConfigError(f"unknown mode {mode!r}")
    trials = list(evaluation.trials)
    categories = _categories(trials)
    routing = {
        name: _safe_decision(aggregate(trials, models), PRESETS[name], None, name)
        for name in PRESETS
    }
    by_category = {
        category: _safe_decision(
            aggregate(trials, models, category),
            PRESETS["balanced"],
            category,
            "balanced",
        )
        for category in categories
    }
    return {
        "report_version": 1,
        "project": "grok-agent-arena",
        "project_version": __version__,
        "mode": mode,
        "command": command,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "wall_time_ms": evaluation.wall_time_ms,
        "workers": evaluation.workers,
        "disclaimer": DISCLAIMER,
        "formula": FORMULA,
        "presets": {name: asdict(weights) for name, weights in PRESETS.items()},
        "suite": {
            "name": suite.name,
            "description": suite.description,
            "task_count": len(suite.tasks),
        },
        "models": list(models),
        "price_table": _prices(prices),
        "tasks": [
            {
                "id": task.id,
                "title": task.title,
                "category": task.category,
                "difficulty": task.difficulty,
            }
            for task in suite.tasks
        ],
        "trials": [asdict(trial) for trial in trials],
        "aggregates": [asdict(row) for row in aggregate(trials, models)],
        "category_aggregates": {
            category: [asdict(row) for row in aggregate(trials, models, category)]
            for category in categories
        },
        "routing": {
            **routing,
            "by_category": by_category,
        },
    }


def write_outputs(out_dir: Path, report: dict[str, object]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    dashboard_path = out_dir / "dashboard.html"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    dashboard_path.write_text(render_dashboard(report), encoding="utf-8")
    return report_path, dashboard_path


def trials_from_report(report: dict[str, object]) -> list[TrialResult]:
    rows = report.get("trials")
    if not isinstance(rows, list):
        raise ConfigError("report trials must be a list")
    trials: list[TrialResult] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ConfigError("each trial must be an object")
        try:
            trials.append(TrialResult(**row))
        except TypeError as exc:
            raise ConfigError(f"trial is missing fields: {exc}") from exc
    return trials


def load_report(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"could not read report {path}: {exc}") from exc
    if not isinstance(data, dict) or "trials" not in data or "models" not in data:
        raise ConfigError(f"{path} is not a grok-agent-arena report")
    return data


def _safe_decision(
    rows: list,
    weights: Weights,
    category: str | None,
    preset: str | None,
    constraints: Constraints | None = None,
) -> dict[str, object]:
    try:
        decision = rank_models(
            rows,
            weights,
            constraints,
            category=category,
            preset=preset,
        )
    except NoEligibleModelError as exc:
        normalized = weights.normalized()
        return {
            "ok": False,
            "chosen": None,
            "score": None,
            "preset": preset,
            "category": category,
            "weights": asdict(normalized),
            "formula": FORMULA,
            "scores": [],
            "rejected": list(exc.rejected),
            "error": str(exc),
        }
    return _decision_dict(decision)


def _decision_dict(decision: RouteDecision) -> dict[str, object]:
    return {
        "ok": True,
        "chosen": decision.chosen,
        "score": decision.score,
        "preset": decision.preset,
        "category": decision.category,
        "weights": asdict(decision.weights),
        "formula": FORMULA,
        "scores": [asdict(item) for item in decision.scores],
        "rejected": [dict(item) for item in decision.rejected],
        "error": None,
    }


def _prices(prices: PriceTable) -> dict[str, object]:
    def row(rate) -> dict[str, float]:
        return {
            "input_per_million": rate.input_per_million,
            "output_per_million": rate.output_per_million,
        }

    return {
        "currency": prices.currency,
        "models": {name: row(rate) for name, rate in prices.models.items()},
        "default": row(prices.default),
    }


def _categories(trials: list[TrialResult]) -> list[str]:
    categories: list[str] = []
    for trial in trials:
        if trial.category not in categories:
            categories.append(trial.category)
    return categories
