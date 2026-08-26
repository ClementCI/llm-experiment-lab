from app.services.experiments.metrics import ConfigurationMetrics, percentile
from app.services.experiments.recommendation import check_constraints, recommend


def make_metrics(
    config_id: str,
    name: str = "cfg",
    quality: float = 0.95,
    cost: float = 0.01,
    p95_ms: float = 1500.0,
    failure_rate: float = 0.0,
) -> ConfigurationMetrics:
    return ConfigurationMetrics(
        configuration_id=config_id,
        configuration_name=name,
        total_cases=100,
        successful_cases=100,
        quality_score=quality,
        failure_rate=failure_rate,
        avg_latency_ms=p95_ms * 0.7,
        p50_latency_ms=p95_ms * 0.6,
        p95_latency_ms=p95_ms,
        total_input_tokens=1000,
        total_output_tokens=500,
        avg_cost_per_request=cost,
        total_cost=cost * 100,
        retry_count=0,
    )


class TestPercentile:
    def test_p50_of_known_series(self):
        assert percentile([1, 2, 3, 4, 5], 50) == 3

    def test_p95_returns_an_observed_value(self):
        values = [float(i) for i in range(1, 101)]
        assert percentile(values, 95) in values

    def test_empty_series_is_zero(self):
        assert percentile([], 95) == 0.0


class TestConstraints:
    def test_config_meeting_everything_is_satisfied(self):
        check = check_constraints(
            make_metrics("a", quality=0.96, cost=0.014, p95_ms=1800),
            {"min_quality": 0.95, "max_cost_per_request": 0.02, "max_p95_latency_s": 2.0},
        )
        assert check.satisfied
        assert check.violations == []

    def test_quality_shortfall_is_reported(self):
        check = check_constraints(make_metrics("a", quality=0.90), {"min_quality": 0.95})
        assert not check.satisfied
        assert "quality" in check.violations[0]

    def test_cost_overrun_is_reported(self):
        check = check_constraints(make_metrics("a", cost=0.05), {"max_cost_per_request": 0.03})
        assert not check.satisfied
        assert "cost/request" in check.violations[0]

    def test_latency_overrun_uses_p95_in_seconds(self):
        check = check_constraints(make_metrics("a", p95_ms=5200), {"max_p95_latency_s": 2.5})
        assert not check.satisfied
        assert "p95 latency" in check.violations[0]

    def test_all_violations_are_collected_not_just_the_first(self):
        check = check_constraints(
            make_metrics("a", quality=0.5, cost=1.0, p95_ms=9000),
            {"min_quality": 0.95, "max_cost_per_request": 0.03, "max_p95_latency_s": 2.5},
        )
        assert len(check.violations) == 3

    def test_absent_constraints_are_not_enforced(self):
        assert check_constraints(make_metrics("a", quality=0.1), {}).satisfied


class TestRecommend:
    def test_picks_highest_quality_among_valid(self):
        result = recommend(
            [
                make_metrics("a", "Claude+V1", quality=0.938, cost=0.018, p95_ms=2100),
                make_metrics("b", "Claude+V2", quality=0.961, cost=0.021, p95_ms=2400),
                make_metrics("c", "GPT+V1", quality=0.947, cost=0.012, p95_ms=1600),
                make_metrics("d", "GPT+V2", quality=0.958, cost=0.014, p95_ms=1800),
            ],
            {"min_quality": 0.95, "max_cost_per_request": 0.02, "max_p95_latency_s": 2.0},
            ["quality", "cost", "latency"],
        )
        # Claude+V2 has the best quality but violates cost and latency;
        # GPT+V2 is the best config that actually satisfies every constraint.
        assert result.configuration_id == "d"
        assert "GPT+V2" in result.reason

    def test_a_disqualified_config_never_wins_despite_best_quality(self):
        result = recommend(
            [
                make_metrics("expensive", "Expensive", quality=0.99, cost=0.50),
                make_metrics("cheap", "Cheap", quality=0.96, cost=0.01),
            ],
            {"min_quality": 0.95, "max_cost_per_request": 0.03},
        )
        assert result.configuration_id == "cheap"

    def test_cost_priority_changes_the_winner(self):
        configs = [
            make_metrics("hi", "HighQuality", quality=0.99, cost=0.02),
            make_metrics("lo", "LowCost", quality=0.96, cost=0.001),
        ]
        constraints = {"min_quality": 0.95, "max_cost_per_request": 0.03}
        assert recommend(configs, constraints, ["quality", "cost"]).configuration_id == "hi"
        assert recommend(configs, constraints, ["cost", "quality"]).configuration_id == "lo"

    def test_no_valid_config_returns_none_with_explanation(self):
        result = recommend(
            [make_metrics("a", "TooSlow", quality=0.99, p95_ms=9000)],
            {"max_p95_latency_s": 2.0},
        )
        assert result.configuration_id is None
        assert "No configuration satisfied" in result.reason
        assert "TooSlow" in result.reason
        # Even with no winner, the user still gets a ranking to inspect.
        assert result.ranked_configuration_ids == ["a"]

    def test_reason_names_the_axis_that_decided_it(self):
        # Equal quality, so cost decides. Without this the explanation reads as
        # if the winner were simply better, which it is not.
        result = recommend(
            [
                make_metrics("a", "cheap", quality=1.0, cost=0.00002633, p95_ms=3090),
                make_metrics("b", "pricey", quality=1.0, cost=0.00003440, p95_ms=1140),
            ],
            {},
            ["quality", "cost", "latency"],
        )
        assert result.configuration_id == "a"
        assert "Decided on cost" in result.reason
        assert "tie on quality" in result.reason

    def test_reason_shows_costs_that_differ_below_a_cent(self):
        result = recommend(
            [
                make_metrics("a", "cheap", quality=1.0, cost=0.00002633),
                make_metrics("b", "pricey", quality=1.0, cost=0.00003440),
            ],
            {},
            ["quality", "cost"],
        )
        # Rounded to five decimals both are "$0.00003" and the deciding factor
        # would be invisible in the very sentence explaining it.
        assert "0.00002633" in result.reason
        assert "0.0000344" in result.reason

    def test_reason_says_which_axes_were_irrelevant(self):
        result = recommend(
            [
                make_metrics("a", "best", quality=0.99, cost=0.5, p95_ms=9000),
                make_metrics("b", "other", quality=0.90, cost=0.001, p95_ms=100),
            ],
            {},
            ["quality", "cost", "latency"],
        )
        # The winner is worse on both lower axes; saying so pre-empts "why did
        # it pick the slow expensive one".
        assert "Decided on quality" in result.reason
        assert "did not affect the outcome" in result.reason

    def test_exact_tie_is_reported_as_a_tie_break(self):
        result = recommend(
            [
                make_metrics("a", "alpha", quality=1.0, cost=0.00002, p95_ms=1000),
                make_metrics("b", "beta", quality=1.0, cost=0.00002, p95_ms=1000),
            ],
            {},
        )
        # Claiming a winner without saying it was arbitrary would overstate it.
        assert "tied" in result.reason
        assert "tie-break" in result.reason

    def test_single_valid_config_has_no_comparison_clause(self):
        result = recommend(
            [
                make_metrics("a", "only", quality=0.99),
                make_metrics("b", "disqualified", quality=0.50),
            ],
            {"min_quality": 0.95},
        )
        assert result.configuration_id == "a"
        assert "Decided on" not in result.reason
        assert "1 of 2 configurations satisfied" in result.reason

    def test_ranking_lists_every_valid_config_best_first(self):
        result = recommend(
            [
                make_metrics("a", "A", quality=0.96),
                make_metrics("b", "B", quality=0.99),
                make_metrics("c", "C", quality=0.97),
            ],
            {"min_quality": 0.95},
            ["quality"],
        )
        assert result.ranked_configuration_ids == ["b", "c", "a"]
