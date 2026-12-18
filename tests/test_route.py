import pytest

from grok_agent_arena.errors import ConfigError, NoEligibleModelError
from grok_agent_arena.models import Aggregate, Constraints, Weights
from grok_agent_arena.route import rank_models, ratio_scores


def make_agg(
    model: str,
    pass_rate: float = 1.0,
    cost: float | None = 1.0,
    latency: float | None = 100.0,
) -> Aggregate:
    return Aggregate(
        model=model,
        category=None,
        trials=2,
        passed=int(pass_rate * 2),
        pass_rate=pass_rate,
        mean_field_coverage=pass_rate,
        mean_latency_ms=latency,
        mean_prompt_tokens=10 if cost is not None else None,
        mean_completion_tokens=10 if cost is not None else None,
        mean_cost_usd=cost,
        total_cost_usd=0 if cost is None else cost,
    )


def test_lowest_cost_and_latency_score_one():
    scores = ratio_scores([4, 2, 1])
    assert scores == pytest.approx([0.25, 0.5, 1])


def test_zero_lowest_value_does_not_divide():
    assert ratio_scores([0, 5, 0]) == [1, 0, 1]


def test_balanced_weights_pick_the_cheapest_when_quality_matches():
    aggregates = [
        make_agg("alpha", cost=4, latency=4),
        make_agg("beta", cost=2, latency=2),
        make_agg("gamma", cost=1, latency=1),
    ]
    decision = rank_models(aggregates, Weights(0.5, 0.25, 0.25))
    assert decision.chosen == "gamma"
    assert decision.score == pytest.approx(1)
    by_model = {item.model: item for item in decision.scores}
    assert by_model["alpha"].score == pytest.approx(0.625)
    assert by_model["alpha"].cost_score == pytest.approx(0.25)
    assert by_model["beta"].latency_score == pytest.approx(0.5)


def test_weights_are_normalized_before_scoring():
    decision = rank_models(
        [make_agg("alpha", cost=4, latency=4), make_agg("gamma", cost=1, latency=1)],
        Weights(2, 1, 1),
    )
    assert decision.weights == Weights(0.5, 0.25, 0.25)


def test_constraints_drop_models_before_ratios_are_computed():
    aggregates = [
        make_agg("alpha", pass_rate=1.0, cost=4, latency=4),
        make_agg("beta", pass_rate=0.5, cost=1, latency=1),
    ]
    decision = rank_models(
        aggregates,
        Weights(0.5, 0.25, 0.25),
        Constraints(min_pass_rate=0.9),
    )
    assert decision.chosen == "alpha"
    assert decision.scores[0].cost_score == 1
    assert decision.scores[0].latency_score == 1
    assert [item["model"] for item in decision.rejected] == ["beta"]


def test_tie_break_uses_pass_rate_then_cost_then_name():
    same_score = rank_models(
        [
            make_agg("low", pass_rate=0.5, cost=1, latency=5),
            make_agg("high", pass_rate=1, cost=1, latency=5),
        ],
        Weights(0, 1, 0),
    )
    assert same_score.chosen == "high"
    assert same_score.scores[0].score == same_score.scores[1].score

    same_quality = rank_models(
        [make_agg("pricey", cost=5, latency=1), make_agg("cheap", cost=1, latency=9)],
        Weights(1, 0, 0),
    )
    assert same_quality.chosen == "cheap"

    names = rank_models(
        [make_agg("m-b", cost=1, latency=1), make_agg("m-a", cost=1, latency=1)],
        Weights(1, 0, 0),
    )
    assert names.chosen == "m-a"


def test_max_cost_constraint():
    decision = rank_models(
        [make_agg("pricey", cost=5, latency=1), make_agg("cheap", cost=1, latency=1)],
        Weights(0, 1, 0),
        Constraints(max_mean_cost_usd=2),
    )
    assert decision.chosen == "cheap"
    assert decision.rejected[0]["model"] == "pricey"


def test_model_with_no_successful_call_is_rejected():
    unknown = make_agg("down", cost=None, latency=None)
    with pytest.raises(NoEligibleModelError) as caught:
        rank_models([unknown], Weights(1, 0, 0))
    assert "unknown" in str(caught.value)


def test_negative_and_empty_weights():
    with pytest.raises(ConfigError):
        Weights(-0.1, 1, 0).normalized()
    with pytest.raises(ConfigError):
        Weights(0, 0, 0).normalized()
