"""Shared display formatters for the CLI and the dashboard."""

from __future__ import annotations


def format_cost(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"${value:.6f}"


def format_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.0f} ms"


def format_percent(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def format_score(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def format_tokens(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.1f}"


def format_pass(passed: int, trials: int) -> str:
    return f"{passed}/{trials}"
