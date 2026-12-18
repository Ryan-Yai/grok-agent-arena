"""Expected failures the CLI can print without a traceback."""


class ArenaError(Exception):
    """Base class for errors the caller can correct."""


class ConfigError(ArenaError):
    """A task file, price table, script, or weight is invalid."""


class ProviderError(ArenaError):
    """A model call failed before a completion was available."""


class NoEligibleModelError(ArenaError):
    """Every candidate was removed by a routing constraint."""

    def __init__(self, rejected: list[dict[str, object]]) -> None:
        self.rejected = rejected
        lines = ["no model satisfied the routing constraints"]
        for item in rejected:
            reasons = item.get("reasons", [])
            if isinstance(reasons, list):
                detail = "; ".join(str(reason) for reason in reasons)
            else:
                detail = str(reasons)
            lines.append(f"  {item.get('model', '?')}: {detail}")
        super().__init__("\n".join(lines))
