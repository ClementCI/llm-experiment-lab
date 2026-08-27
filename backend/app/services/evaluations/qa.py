"""Question-answering scoring: correctness, groundedness, citations.

Answer correctness alone cannot distinguish an answer derived from the supplied
context from one the model happened to know — or invented. Groundedness and
citation checking separate "right answer" from "right answer for the right
reason", which is the distinction that matters when the point of the system is
to be trustworthy about a specific corpus.

The groundedness measure here is lexical: it asks whether the answer's content
words appear in the context. That catches a fabricated answer but will also
penalise a correct one that paraphrases heavily, so it is reported as a separate
signal rather than folded into correctness, and the LLM judge remains the
primary metric for this task type.
"""

import re
from typing import Any

from app.core.enums import FailureCategory
from app.services.evaluations.deterministic import EvalResult
from app.services.evaluations.text import token_f1, tokenize

# Function words carry no evidence of grounding — an answer is not supported by
# the context merely because both contain "the".
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)

# Bracketed markers, the convention the citation prompt asks models to use.
_CITATION = re.compile(r"\[(\d+)\]")

GROUNDEDNESS_THRESHOLD = 0.6


def _context_of(item_input: str, metadata: dict[str, Any] | None) -> str | None:
    """Context may be supplied explicitly or embedded in the question text."""
    if metadata:
        for key in ("context", "passage", "document", "source"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, list) and value:
                return "\n".join(str(v) for v in value)

    # Fall back to a "Context: ... Question: ..." layout in the input itself.
    match = re.search(r"context\s*:\s*(.+?)(?:\n\s*question\s*:|\Z)", item_input, re.I | re.S)
    return match.group(1).strip() if match else None


def _expected_answer(expected: object) -> str:
    if isinstance(expected, dict):
        for key in ("answer", "text", "output"):
            if isinstance(expected.get(key), str):
                return expected[key]
    return expected if isinstance(expected, str) else str(expected)


def _expected_citations(expected: object) -> list[str] | None:
    """Which passages the reference answer cites.

    Read from the reference text's own [n] markers, the same way they are read
    from the model's answer — so reference and candidate are parsed by one rule
    and a reference that cites nothing still catches a model that cites anyway.
    """
    if isinstance(expected, dict):
        cites = expected.get("citations")
        return [str(c) for c in cites] if isinstance(cites, list) else None
    if isinstance(expected, str):
        return _CITATION.findall(expected)
    return None


def groundedness(answer: str, context: str) -> float:
    """Fraction of the answer's content words that appear in the context."""
    content = [t for t in tokenize(answer) if t not in _STOPWORDS]
    if not content:
        return 0.0
    supported = set(tokenize(context))
    return sum(1 for token in content if token in supported) / len(content)


def citation_score(answer: str, expected: list[str]) -> tuple[float, list[str], list[str]]:
    """F1 over cited markers, plus what was missed and what was invented."""
    found = set(_CITATION.findall(answer))
    wanted = {str(c).strip("[]") for c in expected}

    missing = sorted(wanted - found)
    spurious = sorted(found - wanted)
    if not wanted:
        # Nothing to cite: citing anything anyway is the only way to be wrong.
        return (1.0 if not found else 0.0), missing, spurious

    hits = len(wanted & found)
    if hits == 0:
        return 0.0, missing, spurious
    precision = hits / len(found)
    recall = hits / len(wanted)
    return 2 * precision * recall / (precision + recall), missing, spurious


def qa_correctness(
    raw_output: str,
    expected: object,
    item_input: str = "",
    metadata: dict[str, Any] | None = None,
) -> EvalResult:
    """Answer overlap, with groundedness and citations when available."""
    answer = raw_output or ""
    reference = _expected_answer(expected)

    correctness = token_f1(answer, reference)
    criteria: dict[str, Any] = {"answer_token_f1": round(correctness, 4)}
    failures: list[tuple[FailureCategory, str]] = []

    if not answer.strip():
        failures.append((FailureCategory.WRONG_VALUE, "model returned an empty answer"))

    context = _context_of(item_input, metadata)
    if context:
        support = groundedness(answer, context)
        criteria["groundedness"] = round(support, 4)
        criteria["groundedness_note"] = "lexical overlap with the context, not entailment"
        if answer.strip() and support < GROUNDEDNESS_THRESHOLD:
            failures.append(
                (
                    FailureCategory.HALLUCINATION,
                    f"only {support:.0%} of the answer's content words appear in the "
                    "supplied context",
                )
            )

    wanted_citations = _expected_citations(expected)
    if wanted_citations is not None:
        score, missing, spurious = citation_score(answer, wanted_citations)
        criteria["citation_f1"] = round(score, 4)
        if missing:
            criteria["citations_missing"] = missing
        if spurious:
            criteria["citations_unexpected"] = spurious
        if score < 1.0:
            detail = []
            if missing:
                detail.append(f"missing {missing}")
            if spurious:
                detail.append(f"unexpected {spurious}")
            failures.append(
                (
                    FailureCategory.WRONG_CITATION,
                    "citations " + " and ".join(detail or ["did not match"]),
                )
            )

    return EvalResult(score=round(correctness, 4), criteria=criteria, failures=failures)
