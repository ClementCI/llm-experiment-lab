"""A deterministic, offline provider.

This is not a stub that replays canned answers. It is a deliberately naive
rule-based extractor: given the same prompt it computes the same output, with no
network, no key, and no cost. Everything downstream — scoring, failure
categorisation, aggregation, ranking — then runs for real against it.

That makes it useful for two things:

1. Developing and demonstrating the platform with no provider key, where the only
   fabricated part is the model response and every number is genuinely measured.
2. Serving as a baseline candidate in a real experiment. "Does the LLM actually
   beat a regex?" is a fair question for an extraction task, and a platform that
   treats cost as a first-class metric should be able to ask it.

Its failures are real failures. The heuristics below genuinely mishandle
multi-currency documents, European decimal separators, and totals that follow a
credit note — which is exactly what makes it a useful thing to benchmark against.
"""

import json
import re
from typing import Any

from app.core.enums import ProviderName

# Pure functions over strings, with no dependency back on the provider layer.
from app.services.evaluations.text import rouge_l, rouge_n, token_f1
from app.services.providers.base import GenerationParams, LLMResponse, Message

# Naive on purpose: first currency mentioned wins, which is wrong whenever a
# document quotes one currency and bills in another.
_CURRENCY = re.compile(r"\b(EUR|USD|GBP|JPY|CHF|CAD|AUD|SEK|NOK|DKK)\b")

# Plain decimals only. "1.234.567,89" is not matched as a whole, so European
# thousands separators are misread — again, on purpose.
_AMOUNT = re.compile(r"\d+(?:,\d{3})*(?:\.\d{1,2})?")

_IDENTIFIER = re.compile(r"\b([A-Z][A-Z0-9]*(?:[-/][A-Z0-9]+)+)\b")


def _extract_identifier(text: str) -> str | None:
    """First token that looks like a reference (letters, then dashes/digits)."""
    match = _IDENTIFIER.search(text)
    return match.group(1) if match else None


def _extract_amount(text: str) -> float | None:
    """Last plain decimal in the document.

    "Last" approximates "the total is stated at the end", which holds often
    enough to be useful and fails on documents that append a converted amount or
    a prior balance.
    """
    matches = _AMOUNT.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def naive_extract(text: str) -> dict[str, Any]:
    currency = _CURRENCY.search(text)
    return {
        "invoice_number": _extract_identifier(text),
        "total": _extract_amount(text),
        "currency": currency.group(1) if currency else None,
    }


# The judge sends a fixed template, so the mock can recognise it and answer in
# the shape the judge parser expects. Coupled to judge.JUDGE_TEMPLATE by
# necessity: without this the mock would return an extraction where a judgement
# was asked for, and every judge evaluation would score zero.
_JUDGE_PROMPT = re.compile(
    r"Reference answer:\s*(?P<reference>.*?)\s*Candidate answer:\s*(?P<candidate>.*?)\s*"
    r"Score the candidate on these criteria:\s*(?P<criteria>.*)",
    re.DOTALL,
)


def _as_fields(blob: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(blob)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _prose_criterion(name: str, candidate: str, reference: str) -> float:
    """Score one criterion by a word-overlap measure that suits it.

    Not equivalent to what a model judges, but each number is genuinely
    computed and the criteria differ from one another, so an offline run shows a
    spread instead of one repeated figure.
    """
    match name.strip().casefold():
        case "completeness":
            # Did the answer cover the reference? Recall-oriented.
            return rouge_n(candidate, reference, 1)
        case "clarity" | "relevance":
            # Order-sensitive overlap: the closest cheap proxy for phrasing.
            return rouge_l(candidate, reference)
        case _:
            # correctness, groundedness and anything else: balanced overlap.
            return token_f1(candidate, reference)


def judge_like_response(prompt: str) -> str | None:
    """Score a candidate against a reference without a model.

    Deterministic and actually computed — not a canned verdict. Structured
    answers are compared field by field; prose is compared by word overlap.

    Overlap is a weak stand-in for judgement: it cannot tell a correct
    paraphrase from a wrong answer, so it under-rates good writing that reaches
    the same meaning by different words. It is used because the alternative —
    demanding the candidate match the reference exactly — scored every prose
    answer zero and made offline generation and question-answering runs look
    uniformly broken rather than merely ungraded.
    """
    match = _JUDGE_PROMPT.search(prompt)
    if match is None:
        return None

    reference_fields = _as_fields(match.group("reference"))
    candidate_fields = _as_fields(match.group("candidate"))
    names = [c.strip() for c in match.group("criteria").split(",") if c.strip()] or ["correctness"]

    if reference_fields and candidate_fields:
        agreed = sum(1 for k, v in reference_fields.items() if candidate_fields.get(k) == v)
        score = round(agreed / len(reference_fields), 4)
        return json.dumps(
            {
                "criteria": dict.fromkeys(names, score),
                "reason": f"{agreed} of {len(reference_fields)} reference fields matched exactly.",
            }
        )

    reference, candidate = match.group("reference").strip(), match.group("candidate").strip()
    scores = {name: round(_prose_criterion(name, candidate, reference), 4) for name in names}
    mean = sum(scores.values()) / len(scores)
    return json.dumps(
        {
            "criteria": scores,
            "reason": (
                f"Word overlap with the reference averages {mean:.0%}. "
                "Scored without a model, so wording is measured rather than meaning; "
                "a correct paraphrase will be under-rated."
            ),
        }
    )


def _stable_latency_ms(prompt: str) -> float:
    """Plausible, deterministic latency derived from the prompt.

    Real timings would make demo output jitter between runs; a fixed constant
    would make every p50/p95 identical and hide the metric entirely.
    """
    spread = sum(ord(c) for c in prompt[:200]) % 400
    return 120.0 + spread


class MockProvider:
    name = ProviderName.MOCK

    def __init__(self, latency_ms: float | None = None) -> None:
        # Overridable so tests can pin timings; None means derive from the prompt.
        self._latency_ms = latency_ms

    async def generate(self, messages: list[Message], params: GenerationParams) -> LLMResponse:
        prompt = messages[-1].content if messages else ""

        judged = judge_like_response(prompt) if params.json_mode else None
        if judged is not None:
            content = judged
        elif params.json_mode:
            content = json.dumps(naive_extract(prompt))
        else:
            # Longest word in the prompt. Genuinely derived from the input and
            # deterministic, so classification and generation scoring have real
            # predictions to work with — and it is reliably wrong in an
            # interesting way, which is what makes it useful as a baseline.
            tokens = re.findall(r"\b\w{3,}\b", prompt)
            content = max(tokens, key=len) if tokens else ""

        # Report a derived figure rather than the real (microsecond) compute, so
        # latency metrics stay reproducible and remain visibly exercised.
        latency_ms = (
            self._latency_ms if self._latency_ms is not None else _stable_latency_ms(prompt)
        )

        input_tokens = max(1, len(prompt) // 4)
        output_tokens = max(1, len(content) // 4)
        return LLMResponse(
            provider=self.name,
            model=params.model,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            # No API call means no API cost. This is accurate rather than a
            # placeholder, and it is why a mock or local model can win a
            # cost-constrained comparison outright.
            estimated_cost=0.0,
            finish_reason="end_turn",
            metadata={"deterministic": True},
        )
