"""Extract JSON from a chat reply and check it against a contract.

Parsing accepts a raw JSON document, a fenced ```json block, or the first
balanced object or array embedded in prose. Validation then applies a
JSON Schema, required top-level fields, or both.
"""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from grok_agent_arena.errors import ConfigError
from grok_agent_arena.models import Contract, ValidationOutcome

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_REASON_LIMIT = 240


def extract_json(text: str) -> Any:
    """Return the first JSON value found in ``text``.

    Raises ``ValueError`` when nothing in the reply parses.
    """

    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    candidates.extend(match.group(1).strip() for match in _FENCE.finditer(text))
    for opener, closer in (("{", "}"), ("[", "]")):
        span = _balanced_span(text, opener, closer)
        if span:
            candidates.append(span)
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError("no JSON value found")


def validate_output(text: str, contract: Contract) -> ValidationOutcome:
    if contract.json_schema is None and not contract.required_fields:
        raise ConfigError("a task contract needs a JSON schema or required fields")
    try:
        payload = extract_json(text)
    except ValueError:
        return ValidationOutcome(
            parsed=False,
            valid=False,
            field_coverage=0.0,
            failure_reason="response is not JSON",
        )
    coverage = _field_coverage(payload, contract)
    reasons: list[str] = []
    if contract.json_schema is not None:
        reasons.extend(_schema_errors(payload, contract.json_schema))
    if contract.required_fields:
        reasons.extend(_missing_fields(payload, contract.required_fields))
    if reasons:
        return ValidationOutcome(
            parsed=True,
            valid=False,
            field_coverage=coverage,
            failure_reason=_clip(reasons[0]),
        )
    return ValidationOutcome(parsed=True, valid=True, field_coverage=coverage, failure_reason=None)


def _field_coverage(payload: Any, contract: Contract) -> float:
    required = _required_names(contract)
    if not required:
        return 1.0 if isinstance(payload, dict) else 0.0
    if not isinstance(payload, dict):
        return 0.0
    present = sum(1 for name in required if name in payload and payload[name] is not None)
    return present / len(required)


def _required_names(contract: Contract) -> tuple[str, ...]:
    names: list[str] = []
    if contract.json_schema is not None:
        raw = contract.json_schema.get("required", [])
        if isinstance(raw, list):
            names.extend(str(item) for item in raw)
    names.extend(contract.required_fields)
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return tuple(seen)


def _missing_fields(payload: Any, fields: tuple[str, ...]) -> list[str]:
    if not isinstance(payload, dict):
        return ["JSON value must be an object to check required fields"]
    missing = [name for name in fields if name not in payload or payload[name] is None]
    if not missing:
        return []
    listed = ", ".join(missing)
    return [f"missing required field: {listed}"]


def _schema_errors(payload: Any, schema: dict[str, Any]) -> list[str]:
    try:
        validator = Draft202012Validator(schema)
    except SchemaError as exc:
        raise ConfigError(f"task JSON schema is invalid: {exc.message}") from exc
    errors = sorted(validator.iter_errors(payload), key=_error_path)
    if not errors:
        return []
    return [_clip(error.message) for error in errors]


def _error_path(error: ValidationError) -> tuple[str, ...]:
    return tuple(str(part) for part in error.path)


def _balanced_span(text: str, opener: str, closer: str) -> str | None:
    start = text.find(opener)
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _clip(message: str) -> str:
    compact = " ".join(message.split())
    if len(compact) <= _REASON_LIMIT:
        return compact
    return compact[: _REASON_LIMIT - 1] + "â€¦"
