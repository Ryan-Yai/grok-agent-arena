"""Read task suites, price tables, and scripted replies from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from grok_agent_arena.errors import ConfigError
from grok_agent_arena.models import Contract, Suite, Task
from grok_agent_arena.pricing import PriceTable, price_table_from_mapping

_PRESENTATIONS = {"raw", "fence", "preamble", "prose"}


@dataclass(frozen=True)
class ScriptedReply:
    """One deterministic offline completion, before presentation is applied."""

    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    content: str
    presentation: str = "raw"
    preamble: str = ""

    def render(self) -> str:
        """Apply the presentation wrapper the validator will see.

        ``raw`` returns the body as written. ``fence`` wraps it in a json
        code fence. ``preamble`` puts a sentence in front of the body.
        ``prose`` returns the body unchanged and is how a scripted failure
        avoids JSON entirely.
        """

        body = self.content.strip("\n")
        if self.presentation == "raw" or self.presentation == "prose":
            return body
        if self.presentation == "fence":
            return f"```json\n{body.strip()}\n```"
        if self.presentation == "preamble":
            lead = self.preamble.strip() or "Here is the result:"
            return f"{lead}\n{body.strip()}"
        raise ConfigError(f"unknown presentation {self.presentation}")


@dataclass(frozen=True)
class ScriptLibrary:
    model_order: tuple[str, ...]
    replies: dict[tuple[str, str], ScriptedReply]

    def reply_for(self, model: str, task_id: str) -> ScriptedReply:
        try:
            return self.replies[(model, task_id)]
        except KeyError as exc:
            raise ConfigError(f"no scripted reply for model {model!r} task {task_id!r}") from exc

    def require(self, models: list[str], tasks: tuple[Task, ...]) -> None:
        missing = [
            f"{model}/{task.id}"
            for model in models
            for task in tasks
            if (model, task.id) not in self.replies
        ]
        if missing:
            joined = ", ".join(missing)
            raise ConfigError(f"missing scripted replies: {joined}")


def read_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    return _parse_yaml(text, str(path))


def read_bundled_yaml(name: str) -> Any:
    resource = files("grok_agent_arena").joinpath("data", name)
    try:
        text = resource.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read bundled data/{name}: {exc}") from exc
    return _parse_yaml(text, f"data/{name}")


def load_suite(data: Any, label: str = "task suite") -> Suite:
    if not isinstance(data, dict):
        raise ConfigError(f"{label} must be a mapping")
    name = _required_text(data.get("name"), f"{label} name")
    description = _required_text(data.get("description"), f"{label} description")
    default_system = data.get("default_system")
    if default_system is not None:
        default_system = _required_text(default_system, "default_system")
    default_temperature = _temperature(data.get("default_temperature", 0), "default_temperature")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ConfigError(f"{label} needs a non-empty tasks list")
    tasks: list[Task] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_tasks, start=1):
        task = _task(raw, index, default_system, default_temperature)
        if task.id in seen:
            raise ConfigError(f"duplicate task id {task.id}")
        seen.add(task.id)
        tasks.append(task)
    return Suite(name=name, description=description, tasks=tuple(tasks))


def load_price_table(data: Any) -> PriceTable:
    return price_table_from_mapping(data)


def load_scripts(data: Any) -> ScriptLibrary:
    if not isinstance(data, dict):
        raise ConfigError("script file must be a mapping")
    order_raw = data.get("model_order")
    models_raw = data.get("models")
    if not isinstance(order_raw, list) or not order_raw:
        raise ConfigError("script file needs a non-empty model_order list")
    if not isinstance(models_raw, dict) or not models_raw:
        raise ConfigError("script file needs a models mapping")
    model_order = [_required_text(item, "model id") for item in order_raw]
    if len(set(model_order)) != len(model_order):
        raise ConfigError("model_order contains a duplicate")
    if set(model_order) != {str(name) for name in models_raw}:
        raise ConfigError("model_order must list each scripted model once")
    replies: dict[tuple[str, str], ScriptedReply] = {}
    for model in model_order:
        task_map = models_raw[model]
        if not isinstance(task_map, dict) or not task_map:
            raise ConfigError(f"model {model} needs a mapping of task ids")
        for task_id, raw in task_map.items():
            replies[(model, str(task_id))] = _reply(raw, f"{model}/{task_id}")
    return ScriptLibrary(model_order=tuple(model_order), replies=replies)


def load_bundled_suite() -> Suite:
    return load_suite(read_bundled_yaml("demo_tasks.yaml"), "bundled demo tasks")


def load_bundled_prices() -> PriceTable:
    return load_price_table(read_bundled_yaml("prices.yaml"))


def load_bundled_scripts() -> ScriptLibrary:
    return load_scripts(read_bundled_yaml("demo_scripts.yaml"))


def load_suite_file(path: Path) -> Suite:
    return load_suite(read_yaml(path), str(path))


def load_price_file(path: Path) -> PriceTable:
    return load_price_table(read_yaml(path))


def load_script_file(path: Path) -> ScriptLibrary:
    return load_scripts(read_yaml(path))


def _parse_yaml(text: str, label: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {label}: {exc}") from exc


def _task(
    raw: Any,
    index: int,
    default_system: str | None,
    default_temperature: float,
) -> Task:
    label = f"task {index}"
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} must be a mapping")
    task_id = _required_text(raw.get("id"), f"{label} id")
    system = raw.get("system", default_system)
    if system is not None:
        system = _required_text(system, f"{task_id} system")
    schema = raw.get("schema")
    required = raw.get("required_fields") or []
    if schema is not None and not isinstance(schema, dict):
        raise ConfigError(f"{task_id} schema must be a mapping")
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        raise ConfigError(f"{task_id} required_fields must be a list of strings")
    if schema is None and not required:
        raise ConfigError(f"{task_id} needs a schema or required_fields")
    return Task(
        id=task_id,
        title=_required_text(raw.get("title"), f"{task_id} title"),
        category=_required_text(raw.get("category"), f"{task_id} category"),
        difficulty=_required_text(raw.get("difficulty"), f"{task_id} difficulty"),
        prompt=_required_text(raw.get("prompt"), f"{task_id} prompt"),
        system=system,
        temperature=_temperature(
            raw.get("temperature", default_temperature), f"{task_id} temperature"
        ),
        contract=Contract(json_schema=schema, required_fields=tuple(required)),
    )


def _reply(raw: Any, label: str) -> ScriptedReply:
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} must be a mapping")
    presentation = str(raw.get("presentation") or "raw")
    if presentation not in _PRESENTATIONS:
        raise ConfigError(f"{label} presentation must be one of {sorted(_PRESENTATIONS)}")
    content = raw.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ConfigError(f"{label} needs content")
    preamble = raw.get("preamble") or ""
    if not isinstance(preamble, str):
        raise ConfigError(f"{label} preamble must be a string")
    return ScriptedReply(
        latency_ms=_non_negative_number(raw.get("latency_ms"), f"{label} latency_ms"),
        prompt_tokens=_non_negative_int(raw.get("prompt_tokens"), f"{label} prompt_tokens"),
        completion_tokens=_non_negative_int(
            raw.get("completion_tokens"), f"{label} completion_tokens"
        ),
        content=content,
        presentation=presentation,
        preamble=preamble,
    )


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _temperature(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{label} must be a number")
    temperature = float(value)
    if temperature < 0 or temperature > 2:
        raise ConfigError(f"{label} must be between 0 and 2")
    return temperature


def _non_negative_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{label} must be a number")
    number = float(value)
    if number < 0:
        raise ConfigError(f"{label} must be non-negative")
    return number


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer")
    if value < 0:
        raise ConfigError(f"{label} must be non-negative")
    return value
