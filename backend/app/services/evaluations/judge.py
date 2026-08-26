import json

from app.core.enums import FailureCategory, ProviderName
from app.core.exceptions import ProviderError
from app.services.evaluations.deterministic import EvalResult, parse_json_output
from app.services.providers.base import GenerationParams, Message
from app.services.providers.registry import ProviderRegistry, generate_with_retry

JUDGE_VERSION = "v1"

DEFAULT_CRITERIA = ("correctness", "relevance", "completeness")

# The judge is the primary metric for generation and question answering, so its
# criteria should match what actually matters for each. Asking a QA judge about
# "clarity" wastes the call; not asking it about groundedness misses the point.
CRITERIA_BY_TASK: dict[str, tuple[str, ...]] = {
    "extraction": ("correctness", "completeness"),
    "classification": ("correctness",),
    "generation": ("correctness", "relevance", "completeness", "clarity"),
    "question_answering": ("correctness", "groundedness", "completeness"),
}


def criteria_for(task_type: str | None) -> tuple[str, ...]:
    return CRITERIA_BY_TASK.get(task_type or "", DEFAULT_CRITERIA)


JUDGE_SYSTEM = """You are a strict evaluator of LLM outputs. You score a candidate \
answer against a reference answer.

Return ONLY a JSON object of this exact shape:
{"criteria": {"<criterion>": <float 0..1>, ...}, "reason": "<one or two sentences>"}

Score each requested criterion independently on a 0.0-1.0 scale. Be conservative: \
reserve scores above 0.9 for answers that are genuinely correct and complete. Do not \
reward verbosity or confident tone."""

JUDGE_TEMPLATE = """Task input:
{input}

Reference answer:
{expected}

Candidate answer:
{actual}

Score the candidate on these criteria: {criteria}"""


def default_judge_for(
    generator_provider: ProviderName, available: set[ProviderName]
) -> tuple[ProviderName, str]:
    """Pick a judge that differs from the generator, preferring a different provider.

    Evaluator independence matters more than judge capability here: a model
    scoring its own family's output tends to reward its own idiosyncrasies.
    """
    if generator_provider != ProviderName.ANTHROPIC and ProviderName.ANTHROPIC in available:
        return ProviderName.ANTHROPIC, "claude-haiku-4-5"
    if generator_provider != ProviderName.OPENAI and ProviderName.OPENAI in available:
        return ProviderName.OPENAI, "gpt-4o-mini"
    # Only one provider is configured — fall back to a different model in the
    # same family so the judge is at least not the model under test.
    if ProviderName.ANTHROPIC in available:
        return ProviderName.ANTHROPIC, "claude-haiku-4-5"
    if ProviderName.OPENAI in available:
        return ProviderName.OPENAI, "gpt-4o-mini"
    raise ProviderError("no provider available to act as judge")


class LLMJudge:
    def __init__(self, registry: ProviderRegistry, max_retries: int = 2) -> None:
        self._registry = registry
        self._max_retries = max_retries

    async def evaluate(
        self,
        *,
        task_input: str,
        expected: object,
        actual: str,
        judge_provider: ProviderName,
        judge_model: str,
        generator_provider: ProviderName,
        generator_model: str,
        criteria: tuple[str, ...] = DEFAULT_CRITERIA,
    ) -> EvalResult:
        if judge_provider == generator_provider and judge_model == generator_model:
            raise ProviderError(
                "judge must differ from the configuration under test "
                f"(both are {generator_provider}/{generator_model})"
            )

        expected_text = expected if isinstance(expected, str) else json.dumps(expected, indent=2)
        prompt = JUDGE_TEMPLATE.format(
            input=task_input,
            expected=expected_text,
            actual=actual,
            criteria=", ".join(criteria),
        )
        provider = self._registry.get(judge_provider)
        response, _ = await generate_with_retry(
            provider,
            [Message(role="user", content=prompt)],
            GenerationParams(
                model=judge_model,
                temperature=0.0,
                max_tokens=512,
                system=JUDGE_SYSTEM,
                json_mode=True,
            ),
            self._max_retries,
        )

        parsed = parse_json_output(response.content)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("criteria"), dict):
            return EvalResult(
                score=0.0,
                criteria={"judge_output_valid": False},
                reason="judge returned an unparseable response",
                failures=[(FailureCategory.API_ERROR, "judge returned an unparseable response")],
            )

        scores = {
            name: float(value)
            for name, value in parsed["criteria"].items()
            if isinstance(value, int | float)
        }
        if not scores:
            return EvalResult(
                score=0.0,
                criteria={"judge_output_valid": False},
                reason="judge returned no numeric criteria",
                failures=[(FailureCategory.API_ERROR, "judge returned no numeric criteria")],
            )

        overall = sum(scores.values()) / len(scores)
        return EvalResult(
            score=overall,
            criteria={**scores, "judge_cost": response.estimated_cost},
            reason=str(parsed.get("reason") or "")[:4000],
        )
