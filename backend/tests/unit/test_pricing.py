"""Pricing tests.

Prices come from a synced snapshot, so these assert the *calculation* and the
*coverage* rather than specific dollar values — pinning a price here would turn
every legitimate `sync_pricing.py` run into a test failure.
"""

import pytest

from app.core.enums import ProviderName
from app.services.providers.pricing import (
    EFFORT_LEVELS,
    PROVIDERS_SUPPORTING_EFFORT,
    PROVIDERS_SUPPORTING_TEMPERATURE,
    estimate_cost,
    get_model_spec,
    is_priced,
)

# Models the MVP ships with; these must stay priced for cost comparison to mean
# anything.
SHIPPED_MODELS = [
    (ProviderName.ANTHROPIC, "claude-sonnet-5"),
    (ProviderName.ANTHROPIC, "claude-haiku-4-5"),
    (ProviderName.ANTHROPIC, "claude-opus-5"),
    (ProviderName.OPENAI, "gpt-4o"),
    (ProviderName.OPENAI, "gpt-4o-mini"),
]


class TestCoverage:
    @pytest.mark.parametrize(("provider", "model"), SHIPPED_MODELS)
    def test_shipped_models_are_priced(self, provider, model):
        assert is_priced(provider, model)
        spec = get_model_spec(provider, model)
        assert spec.input_per_mtok > 0
        assert spec.output_per_mtok > 0

    def test_unknown_model_is_reported_as_unpriced(self):
        assert not is_priced(ProviderName.ANTHROPIC, "not-a-real-model")
        assert get_model_spec(ProviderName.ANTHROPIC, "not-a-real-model") is None

    def test_output_tokens_cost_more_than_input(self):
        for provider, model in SHIPPED_MODELS:
            spec = get_model_spec(provider, model)
            assert spec.output_per_mtok > spec.input_per_mtok, model


class TestCostCalculation:
    def test_rate_is_per_million_tokens(self):
        spec = get_model_spec(ProviderName.ANTHROPIC, "claude-haiku-4-5")
        cost = estimate_cost(ProviderName.ANTHROPIC, "claude-haiku-4-5", 1_000_000, 1_000_000)
        assert cost == pytest.approx(spec.input_per_mtok + spec.output_per_mtok)

    def test_input_and_output_are_billed_at_their_own_rates(self):
        spec = get_model_spec(ProviderName.OPENAI, "gpt-4o")
        cost = estimate_cost(ProviderName.OPENAI, "gpt-4o", 1000, 500)
        expected = (1000 * spec.input_per_mtok + 500 * spec.output_per_mtok) / 1_000_000
        assert cost == pytest.approx(expected)

    def test_cost_scales_linearly(self):
        small = estimate_cost(ProviderName.ANTHROPIC, "claude-haiku-4-5", 1_000, 500)
        large = estimate_cost(ProviderName.ANTHROPIC, "claude-haiku-4-5", 10_000, 5_000)
        assert large == pytest.approx(small * 10)

    def test_zero_tokens_cost_nothing(self):
        assert estimate_cost(ProviderName.ANTHROPIC, "claude-haiku-4-5", 0, 0) == 0.0

    def test_unpriced_model_returns_zero_rather_than_raising(self):
        # One unpriced model must not abort an entire experiment; callers guard
        # cost comparisons with is_priced().
        assert estimate_cost(ProviderName.ANTHROPIC, "not-a-real-model", 1000, 1000) == 0.0


class TestProviderCapabilities:
    def test_anthropic_takes_effort_not_temperature(self):
        # The Anthropic SDK removed sampling parameters outright.
        assert ProviderName.ANTHROPIC not in PROVIDERS_SUPPORTING_TEMPERATURE
        assert ProviderName.ANTHROPIC in PROVIDERS_SUPPORTING_EFFORT

    def test_openai_takes_temperature_not_effort(self):
        assert ProviderName.OPENAI in PROVIDERS_SUPPORTING_TEMPERATURE
        assert ProviderName.OPENAI not in PROVIDERS_SUPPORTING_EFFORT

    def test_effort_levels_are_ordered_cheapest_first(self):
        assert EFFORT_LEVELS[0] == "low"
        assert EFFORT_LEVELS[-1] == "max"
