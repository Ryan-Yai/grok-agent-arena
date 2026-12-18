import pytest

from grok_agent_arena.errors import ConfigError
from grok_agent_arena.pricing import price_table_from_mapping


def _table():
    return price_table_from_mapping(
        {
            "currency": "USD",
            "models": {
                "grok-4": {"input_per_million": 3.0, "output_per_million": 15.0},
            },
            "default": {"input_per_million": 1.0, "output_per_million": 4.0},
        }
    )


def test_estimate_uses_the_model_row():
    cost, used_default = _table().estimate("grok-4", 640, 180)
    assert cost == pytest.approx(640 * 3 / 1_000_000 + 180 * 15 / 1_000_000)
    assert used_default is False


def test_unknown_model_uses_the_default_row():
    cost, used_default = _table().estimate("local-model", 1_000_000, 500_000)
    assert cost == pytest.approx(1.0 + 2.0)
    assert used_default is True


def test_zero_tokens_are_free():
    cost, _ = _table().estimate("grok-4", 0, 0)
    assert cost == 0


def test_negative_tokens_are_rejected():
    with pytest.raises(ConfigError):
        _table().estimate("grok-4", -1, 0)


def test_negative_price_is_rejected():
    with pytest.raises(ConfigError):
        price_table_from_mapping(
            {
                "models": {},
                "default": {"input_per_million": -1, "output_per_million": 1},
            }
        )
