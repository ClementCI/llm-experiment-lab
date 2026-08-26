"""Deterministic scoring for free-form generated text.

These are a floor, not a verdict. Lexical overlap cannot recognise a correct
paraphrase, so for generation tasks the LLM judge is the primary metric and
these run alongside it: cheap, reproducible, and useful for spotting a
configuration that has collapsed (empty output, echoed prompt, wrong language)
without waiting on a judge.
"""

from app.core.enums import FailureCategory
from app.services.evaluations.deterministic import EvalResult
from app.services.evaluations.text import bleu, rouge_l, rouge_n, token_f1

# Below this the candidate shares almost nothing with the reference. Flagged as
# a failure so it surfaces in the breakdown rather than only depressing a mean.
LOW_OVERLAP_THRESHOLD = 0.15


def _reference_text(expected: object) -> str:
    if isinstance(expected, str):
        return expected
    if isinstance(expected, dict):
        for key in ("answer", "text", "output", "response"):
            if isinstance(expected.get(key), str):
                return expected[key]
    return str(expected)


def generation_similarity(raw_output: str, expected: object) -> EvalResult:
    """Composite lexical overlap, headlined by ROUGE-L.

    ROUGE-L is the headline because it tolerates insertions and reordering
    better than n-gram precision does; the rest are reported alongside so a
    single metric's blind spot is visible.
    """
    reference = _reference_text(expected)
    candidate = raw_output or ""

    scores = {
        "rouge_1": round(rouge_n(candidate, reference, 1), 4),
        "rouge_2": round(rouge_n(candidate, reference, 2), 4),
        "rouge_l": round(rouge_l(candidate, reference), 4),
        "bleu": round(bleu(candidate, reference), 4),
        "token_f1": round(token_f1(candidate, reference), 4),
    }

    failures: list[tuple[FailureCategory, str]] = []
    if not candidate.strip():
        failures.append((FailureCategory.WRONG_VALUE, "model returned an empty response"))
    elif scores["rouge_l"] < LOW_OVERLAP_THRESHOLD:
        failures.append(
            (
                FailureCategory.WRONG_VALUE,
                f"minimal overlap with the reference (ROUGE-L {scores['rouge_l']:.2f}); "
                "may be a valid paraphrase — check the judge score",
            )
        )

    return EvalResult(
        score=scores["rouge_l"],
        criteria={
            **scores,
            "note": "lexical overlap only; a correct paraphrase can score low",
        },
        failures=failures,
    )
