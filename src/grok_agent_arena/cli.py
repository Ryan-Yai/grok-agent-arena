"""Command line for evaluation, routing, and the dashboard."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from grok_agent_arena.errors import ArenaError, ConfigError, NoEligibleModelError
from grok_agent_arena.evaluate import aggregate, evaluate
from grok_agent_arena.format import (
    format_cost,
    format_ms,
    format_pass,
    format_percent,
    format_score,
)
from grok_agent_arena.load import (
    load_bundled_prices,
    load_bundled_scripts,
    load_bundled_suite,
    load_price_file,
    load_script_file,
    load_suite_file,
)
from grok_agent_arena.models import Constraints, TrialResult, Weights
from grok_agent_arena.providers import (
    OpenAICompatibleProvider,
    SimulatorProvider,
    resolve_credentials,
)
from grok_agent_arena.report import build_report, load_report, trials_from_report, write_outputs
from grok_agent_arena.route import FORMULA, PRESETS, rank_models


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        invoked = list(sys.argv[1:] if argv is None else argv)
        return args.func(args, invoked)
    except NoEligibleModelError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ArenaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-arena",
        description=(
            "Evaluate OpenAI-compatible models on agent tasks and route "
            "by quality, cost, and latency."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Run the bundled offline demo")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    demo.add_argument("--workers", type=int, default=8)
    demo.set_defaults(func=_demo)

    evaluate_cmd = commands.add_parser("eval", help="Evaluate models on a task suite")
    evaluate_cmd.add_argument("--tasks", type=Path, help="YAML task suite")
    evaluate_cmd.add_argument(
        "--bundled-tasks",
        action="store_true",
        help="Use the Harbor desk suite shipped with the package",
    )
    evaluate_cmd.add_argument("--prices", type=Path, help="YAML price table")
    evaluate_cmd.add_argument("--scripts", type=Path, help="YAML scripted replies for --offline")
    evaluate_cmd.add_argument("--models", required=True, help="Comma-separated model ids")
    evaluate_cmd.add_argument(
        "--offline",
        action="store_true",
        help="Replay scripts instead of calling an API",
    )
    evaluate_cmd.add_argument("--base-url", help="OpenAI-compatible base URL, including /v1")
    evaluate_cmd.add_argument("--timeout", type=float, default=120.0)
    evaluate_cmd.add_argument("--workers", type=int, default=8)
    evaluate_cmd.add_argument("--out", type=Path, required=True)
    evaluate_cmd.set_defaults(func=_eval)

    route = commands.add_parser("route", help="Apply a policy to a saved report")
    route.add_argument("--report", type=Path, required=True)
    route.add_argument("--preset", choices=tuple(PRESETS))
    route.add_argument("--quality", type=float)
    route.add_argument("--cost", type=float)
    route.add_argument("--latency", type=float)
    route.add_argument("--category")
    route.add_argument("--min-pass-rate", type=float)
    route.add_argument("--max-cost", type=float)
    route.add_argument("--max-latency-ms", type=float)
    route.set_defaults(func=_route)

    dashboard = commands.add_parser("dashboard", help="Rebuild dashboard HTML from a report")
    dashboard.add_argument("--report", type=Path, required=True)
    dashboard.add_argument("--out", type=Path, help="Defaults to dashboard.html beside the report")
    dashboard.set_defaults(func=_dashboard)
    return parser


def _demo(args: argparse.Namespace, invoked: list[str]) -> int:
    suite = load_bundled_suite()
    scripts = load_bundled_scripts()
    models = list(scripts.model_order)
    scripts.require(models, suite.tasks)
    return _finish(
        suite=suite,
        models=models,
        provider=SimulatorProvider(scripts),
        prices=load_bundled_prices(),
        mode="offline",
        command=_command(invoked),
        out=args.out,
        workers=args.workers,
    )


def _eval(args: argparse.Namespace, invoked: list[str]) -> int:
    if bool(args.tasks) == args.bundled_tasks:
        raise ConfigError("pass exactly one of --tasks or --bundled-tasks")
    suite = load_bundled_suite() if args.bundled_tasks else load_suite_file(args.tasks)
    prices = load_price_file(args.prices) if args.prices else load_bundled_prices()
    models = _parse_models(args.models)
    if args.offline:
        scripts = load_script_file(args.scripts) if args.scripts else load_bundled_scripts()
        scripts.require(models, suite.tasks)
        provider = SimulatorProvider(scripts)
        mode = "offline"
    else:
        api_key, base_url = resolve_credentials(dict(os.environ), base_url=args.base_url)
        if not api_key:
            print(
                "error: no API key found. Set ARENA_API_KEY or XAI_API_KEY. "
                "Run `grok-arena demo` to use the offline simulator.",
                file=sys.stderr,
            )
            return 1
        provider = OpenAICompatibleProvider(
            base_url=base_url,
            api_key=api_key,
            timeout=args.timeout,
        )
        mode = "live"
    return _finish(
        suite=suite,
        models=models,
        provider=provider,
        prices=prices,
        mode=mode,
        command=_command(invoked),
        out=args.out,
        workers=args.workers,
    )


def _route(args: argparse.Namespace, invoked: list[str]) -> int:
    del invoked
    report = load_report(args.report)
    trials = trials_from_report(report)
    models = _report_models(report)
    weights, preset = _weights_from_args(args)
    category = args.category
    if category is not None:
        known = _categories(trials)
        if category not in known:
            joined = ", ".join(known) or "(none)"
            raise ConfigError(f"unknown category {category!r}. Known categories: {joined}")
    decision = rank_models(
        aggregate(trials, models, category),
        weights,
        Constraints(
            min_pass_rate=args.min_pass_rate,
            max_mean_cost_usd=args.max_cost,
            max_mean_latency_ms=args.max_latency_ms,
        ),
        category=category,
        preset=preset,
    )
    label = preset or "custom"
    scope = category or "all tasks"
    print(f"{label} policy on {scope}")
    print(FORMULA)
    print(f"chosen {decision.chosen}  score {format_score(decision.score)}")
    print(
        "weights "
        f"quality {decision.weights.quality:.2f} Â· "
        f"cost {decision.weights.cost:.2f} Â· "
        f"latency {decision.weights.latency:.2f}"
    )
    for item in decision.scores:
        print(
            f"  {item.model:<16} {format_score(item.score):>6}  "
            f"quality {format_score(item.quality_score)}  "
            f"cost {format_score(item.cost_score)}  "
            f"latency {format_score(item.latency_score)}"
        )
    for rejected in decision.rejected:
        reasons = rejected.get("reasons", [])
        detail = "; ".join(str(reason) for reason in reasons) if isinstance(reasons, list) else ""
        print(f"  rejected {rejected.get('model')}: {detail}")
    return 0


def _dashboard(args: argparse.Namespace, invoked: list[str]) -> int:
    del invoked
    report = load_report(args.report)
    out = args.out or args.report.parent / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    from grok_agent_arena.dashboard import render_dashboard

    out.write_text(render_dashboard(report), encoding="utf-8")
    print(out)
    return 0


def _finish(*, suite, models, provider, prices, mode, command, out: Path, workers: int) -> int:
    try:
        evaluation = evaluate(
            tasks=suite.tasks,
            models=models,
            provider=provider,
            prices=prices,
            workers=workers,
        )
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    report = build_report(
        suite=suite,
        models=models,
        evaluation=evaluation,
        prices=prices,
        mode=mode,
        command=command,
    )
    report_path, dashboard_path = write_outputs(out, report)
    _print_summary(report, report_path, dashboard_path)
    return 0


def _print_summary(report: dict[str, object], report_path: Path, dashboard_path: Path) -> None:
    suite = report["suite"]
    assert isinstance(suite, dict)
    print(f"{suite['name']} Â· {report['mode']}")
    print(
        f"{suite['task_count']} tasks, {len(report['models'])} models, "
        f"{report['workers']} workers, harness wall {format_ms(float(report['wall_time_ms']))}"
    )
    routing = report["routing"]
    assert isinstance(routing, dict)
    balanced = routing["balanced"]
    assert isinstance(balanced, dict)
    score_by_model = {
        row["model"]: row["score"] for row in balanced.get("scores", []) if isinstance(row, dict)
    }
    print()
    header = f"{'model':<16} {'pass':>12} {'cover':>8} {'latency':>12} {'cost':>12} {'score':>7}"
    print(header)
    aggregates = report["aggregates"]
    assert isinstance(aggregates, list)
    for row in aggregates:
        assert isinstance(row, dict)
        score = score_by_model.get(row["model"])
        print(
            f"{row['model']:<16} "
            f"{_pass_cell(row):>12} "
            f"{format_percent(float(row['mean_field_coverage'])):>8} "
            f"{format_ms(_maybe_float(row.get('mean_latency_ms'))):>12} "
            f"{format_cost(_maybe_float(row.get('mean_cost_usd'))):>12} "
            f"{format_score(None if score is None else float(score)):>7}"
        )
    print()
    for name in ("balanced", "quality", "frugal"):
        decision = routing[name]
        assert isinstance(decision, dict)
        if decision.get("ok"):
            chosen = decision["chosen"]
            score = format_score(float(decision["score"]))
            print(f"{name:<10} {chosen}  score {score}")
        else:
            print(f"{name:<10} no eligible model")
    print()
    print("balanced route by category:")
    by_category = routing["by_category"]
    assert isinstance(by_category, dict)
    for category, decision in by_category.items():
        assert isinstance(decision, dict)
        chosen = decision["chosen"] if decision.get("ok") else "none"
        print(f"  {category:<16} {chosen}")
    print()
    print(FORMULA)
    print(f"report     {report_path}")
    print(f"dashboard  {dashboard_path}")


def _weights_from_args(args: argparse.Namespace) -> tuple[Weights, str | None]:
    explicit = (args.quality, args.cost, args.latency)
    used = [value is not None for value in explicit]
    if args.preset and any(used):
        raise ConfigError("pass a preset or explicit weights, not both")
    if any(used):
        if not all(used):
            raise ConfigError("pass --quality, --cost, and --latency together")
        return Weights(args.quality, args.cost, args.latency), None
    name = args.preset or "balanced"
    return PRESETS[name], name


def _parse_models(text: str) -> list[str]:
    models = [part.strip() for part in text.split(",") if part.strip()]
    if not models:
        raise ConfigError("--models needs at least one model id")
    return models


def _report_models(report: dict[str, object]) -> list[str]:
    models = report.get("models")
    if not isinstance(models, list) or not all(isinstance(item, str) for item in models):
        raise ConfigError("report models must be a list of strings")
    return models


def _categories(trials: list[TrialResult]) -> list[str]:
    categories: list[str] = []
    for trial in trials:
        if trial.category not in categories:
            categories.append(trial.category)
    return categories


def _command(invoked: list[str]) -> str:
    return "grok-arena " + " ".join(invoked)


def _pass_cell(row: dict[str, object]) -> str:
    return (
        f"{format_pass(int(row['passed']), int(row['trials']))} "
        f"{format_percent(float(row['pass_rate']))}"
    )


def _maybe_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


if __name__ == "__main__":
    raise SystemExit(main())
