"""Estimated USD cost from an editable price table.

The table is not downloaded from a provider. Edit
``src/grok_agent_arena/data/prices.yaml`` before treating a figure as a bill.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from grok_agent_arena.errors import ConfigError


@dataclass(frozen=True)
class Rate:
    input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class PriceTable:
    currency: str
    models: dict[str, Rate]
    default: Rate

    def rate_for(self, model: str) -> tuple[Rate, bool]:
        """Return the rate and whether the default row was used."""

        if model in self.models:
            return self.models[model], False
        return self.default, True

    def estimate(
        self, model: str, prompt_tokens: int, completion_tokens: int
    ) -> tuple[float, bool]:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ConfigError("token counts must be non-negative")
        rate, used_default = self.rate_for(model)
        cost = (
            prompt_tokens * rate.input_per_million + completion_tokens * rate.output_per_million
        ) / 1_000_000
        return cost, used_default


def _rate(raw: Any, label: str) -> Rate:
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{label} must be a mapping with input_per_million and output_per_million"
        )
    try:
        input_price = float(raw["input_per_million"])
        output_price = float(raw["output_per_million"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(
            f"{label} needs numeric input_per_million and output_per_million"
        ) from exc
    if input_price < 0 or output_price < 0:
        raise ConfigError(f"{label} prices must be non-negative")
    return Rate(input_price, output_price)


def price_table_from_mapping(data: Any) -> PriceTable:
    if not isinstance(data, dict):
        raise ConfigError("price table must be a mapping")
    currency = str(data.get("currency") or "USD")
    models_raw = data.get("models") or {}
    if not isinstance(models_raw, dict):
        raise ConfigError("price table models must be a mapping")
    models = {str(name): _rate(raw, f"model {name}") for name, raw in models_raw.items()}
    if "default" not in data:
        raise ConfigError("price table needs a default rate for unknown models")
    return PriceTable(currency=currency, models=models, default=_rate(data["default"], "default"))
