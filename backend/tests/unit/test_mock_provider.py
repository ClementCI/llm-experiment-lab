"""The offline mock provider.

Its value depends on it being genuinely deterministic and genuinely fallible: if
it silently got everything right, the no-key demo would show a flawless run that
told the user nothing.
"""

import json

import pytest

from app.core.enums import ProviderName
from app.services.providers.base import GenerationParams, Message
from app.services.providers.mock_provider import (
    MockProvider,
    judge_like_response,
    naive_extract,
)
from app.services.providers.registry import ProviderRegistry


def gen(prompt: str, **kwargs) -> tuple[list[Message], GenerationParams]:
    return [Message(role="user", content=prompt)], GenerationParams(model="rule-based-v1", **kwargs)


class TestDeterminism:
    async def test_same_prompt_yields_identical_output(self):
        provider = MockProvider()
        messages, params = gen("Invoice INV-1 total 10.00 EUR", json_mode=True)

        first = await provider.generate(messages, params)
        second = await provider.generate(messages, params)

        assert first.content == second.content
        # Latency must be stable too, or p50/p95 would drift between runs and
        # the demo's numbers would never reproduce.
        assert first.latency_ms == second.latency_ms

    async def test_different_prompts_yield_different_latencies(self):
        provider = MockProvider()
        a = await provider.generate(*gen("Invoice AAA-1 total 10.00 EUR", json_mode=True))
        b = await provider.generate(*gen("Something else entirely 999.00 USD", json_mode=True))
        # A single constant would make every latency metric meaningless.
        assert a.latency_ms != b.latency_ms


class TestCostAndShape:
    async def test_reports_zero_cost(self):
        response = await MockProvider().generate(*gen("Invoice X-1 1.00 EUR", json_mode=True))
        # Accurate, not a placeholder: no API call means no API cost. This is
        # what lets a mock or local model win a cost-constrained comparison.
        assert response.estimated_cost == 0.0

    async def test_reports_provider_and_token_counts(self):
        response = await MockProvider().generate(*gen("Invoice X-1 1.00 EUR", json_mode=True))
        assert response.provider is ProviderName.MOCK
        assert response.input_tokens > 0
        assert response.output_tokens > 0

    async def test_json_mode_returns_parseable_json(self):
        response = await MockProvider().generate(*gen("Invoice X-1 1.00 EUR", json_mode=True))
        assert isinstance(json.loads(response.content), dict)


class TestExtractionSucceedsOnEasyCases:
    def test_simple_invoice(self):
        result = naive_extract("ACME\nInvoice No: INV-2024-001\nTotal Due: 1200.00 EUR")
        assert result == {
            "invoice_number": "INV-2024-001",
            "total": 1200.00,
            "currency": "EUR",
        }

    def test_slashes_in_identifier(self):
        assert (
            naive_extract("Bill Reference: WE/2024/0456\nTotal: 12000.00 CAD")["invoice_number"]
            == "WE/2024/0456"
        )

    def test_total_after_a_credit_note_is_taken_last(self):
        text = "Invoice SC-0001\nAmount: 99.99 EUR\nCredit: -20.00 EUR\nNet Total: 79.99 EUR"
        assert naive_extract(text)["total"] == 79.99


class TestExtractionFailsHonestly:
    """These are the mistakes that make it worth benchmarking against."""

    def test_multi_currency_picks_the_first_currency_and_is_wrong(self):
        text = "Stark\nNo. SI-1\nQuoted in USD but billed in EUR\nTotal (EUR): 9800.00"
        # The document bills in EUR; the naive rule takes whichever appears first.
        assert naive_extract(text)["currency"] == "USD"

    def test_converted_amount_at_the_end_beats_the_real_total(self):
        text = "Invoice SI-1\nTotal (EUR): 9800.00\nUSD equivalent: 10500.00"
        assert naive_extract(text)["total"] == 10500.00

    def test_european_thousands_separator_is_misread(self):
        text = "Invoice NT-88\nAmount: 1.234.567,89 EUR"
        # Not 1234567.89 — the regex only understands plain decimals.
        assert naive_extract(text)["total"] != 1234567.89

    def test_missing_fields_come_back_as_none_not_invented(self):
        result = naive_extract("no identifiers or amounts here")
        assert result == {"invoice_number": None, "total": None, "currency": None}


class TestJudgeScoresProseByOverlap:
    """Offline judging must produce a graded signal, not a flat zero.

    Demanding an exact match scored every prose answer zero, which made offline
    generation and question-answering runs look uniformly broken rather than
    merely ungraded.
    """

    @staticmethod
    def judge(reference: str, candidate: str, criteria: str = "correctness") -> dict:
        prompt = (
            f"Task input:\nq\n\nReference answer:\n{reference}\n\n"
            f"Candidate answer:\n{candidate}\n\n"
            f"Score the candidate on these criteria: {criteria}"
        )
        return json.loads(judge_like_response(prompt))

    def test_identical_prose_scores_one(self):
        verdict = self.judge("The battery lasts twelve hours.", "The battery lasts twelve hours.")
        assert verdict["criteria"]["correctness"] == 1.0

    def test_close_answer_scores_between_zero_and_one(self):
        verdict = self.judge("The battery lasts twelve hours.", "The battery lasts 12 hours.")
        score = verdict["criteria"]["correctness"]
        # The old exact-match rule returned 0.0 here, which is the bug.
        assert 0.0 < score < 1.0

    def test_unrelated_answer_still_scores_low(self):
        verdict = self.judge("The battery lasts twelve hours.", "Shipping is free in the EU.")
        assert verdict["criteria"]["correctness"] < 0.2

    def test_criteria_are_not_all_the_same_number(self):
        # Each criterion uses a measure suited to it, so an offline run shows a
        # spread rather than one figure repeated.
        verdict = self.judge(
            "The battery lasts twelve hours on a single charge.",
            "Battery: twelve hours per charge, easily.",
            criteria="correctness, completeness, clarity",
        )
        assert len(set(verdict["criteria"].values())) > 1

    def test_reason_admits_it_measures_wording_not_meaning(self):
        verdict = self.judge("a b c", "a b c")
        assert "paraphrase" in verdict["reason"]

    def test_structured_answers_are_still_compared_field_by_field(self):
        verdict = self.judge('{"total": 10, "currency": "EUR"}', '{"total": 10, "currency": "USD"}')
        assert verdict["criteria"]["correctness"] == 0.5
        assert "reference fields" in verdict["reason"]


class TestRegistry:
    def test_mock_needs_no_api_key(self):
        # The whole point of the no-key path: it must resolve without config.
        provider = ProviderRegistry().get(ProviderName.MOCK)
        assert isinstance(provider, MockProvider)

    async def test_mock_makes_no_network_call(self):
        # The autouse socket guard would raise on any outbound connection, so
        # completing at all proves this stays offline.
        response = (
            await ProviderRegistry()
            .get(ProviderName.MOCK)
            .generate(*gen("Invoice X-1 5.00 EUR", json_mode=True))
        )
        assert response.content

    def test_unknown_provider_still_raises(self):
        from app.core.exceptions import ProviderError

        with pytest.raises(ProviderError):
            ProviderRegistry().get(ProviderName.ANTHROPIC)  # no key configured in tests
