import pytest

from grok_agent_arena.errors import ConfigError
from grok_agent_arena.models import Contract
from grok_agent_arena.validate import extract_json, validate_output

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["vendor", "total"],
    "properties": {
        "vendor": {"type": "string"},
        "total": {"type": "number"},
    },
}


def test_raw_json_passes_schema():
    outcome = validate_output('{"vendor": "Harbor", "total": 12.5}', Contract(json_schema=SCHEMA))
    assert outcome.parsed and outcome.valid
    assert outcome.field_coverage == 1
    assert outcome.failure_reason is None


def test_fenced_json_is_extracted():
    text = 'Sure.\n```json\n{"vendor": "Harbor", "total": 3}\n```\n'
    assert extract_json(text) == {"vendor": "Harbor", "total": 3}
    outcome = validate_output(text, Contract(json_schema=SCHEMA))
    assert outcome.valid


def test_prose_around_an_object_is_extracted():
    text = 'Result follows: {"vendor": "Harbor", "total": 3} thanks'
    outcome = validate_output(text, Contract(json_schema=SCHEMA))
    assert outcome.valid


def test_string_is_not_json():
    outcome = validate_output("I would refund the customer.", Contract(json_schema=SCHEMA))
    assert not outcome.parsed
    assert outcome.field_coverage == 0
    assert outcome.failure_reason == "response is not JSON"


def test_wrong_type_fails_with_fields_still_covered():
    outcome = validate_output(
        '{"vendor": "Harbor", "total": "12"}',
        Contract(json_schema=SCHEMA),
    )
    assert outcome.parsed and not outcome.valid
    assert outcome.field_coverage == 1
    assert outcome.failure_reason is not None
    assert "number" in outcome.failure_reason


def test_missing_schema_field():
    outcome = validate_output('{"vendor": "Harbor"}', Contract(json_schema=SCHEMA))
    assert outcome.parsed and not outcome.valid
    assert outcome.field_coverage == 0.5
    assert "total" in (outcome.failure_reason or "")


def test_required_fields_without_a_schema():
    contract = Contract(required_fields=("decision", "reason"))
    passed = validate_output('{"decision": "deny", "reason": "downloaded"}', contract)
    failed = validate_output('{"decision": "deny"}', contract)
    assert passed.valid
    assert not failed.valid
    assert failed.field_coverage == 0.5
    assert "reason" in (failed.failure_reason or "")


def test_null_required_field_does_not_count():
    outcome = validate_output(
        '{"decision": "deny", "reason": null}',
        Contract(required_fields=("decision", "reason")),
    )
    assert not outcome.valid
    assert outcome.field_coverage == 0.5


def test_braces_inside_strings_do_not_confuse_the_scanner():
    text = 'note {"vendor": "a } b", "total": 1}'
    assert extract_json(text)["vendor"] == "a } b"


def test_contract_with_neither_check_is_rejected():
    with pytest.raises(ConfigError):
        validate_output("{}", Contract())
