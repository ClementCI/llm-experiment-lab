import asyncio
import uuid

from app.core.enums import (
    EvaluatorType,
    FailureCategory,
    OutputFormat,
    RunStatus,
    TaskType,
)
from app.core.exceptions import ProviderError, ProviderTimeoutError, RateLimitError
from app.models.dataset import DatasetItem
from app.models.experiment import Configuration
from app.models.run import Evaluation, ExperimentRun, Failure
from app.services.evaluations.classification import classification_accuracy
from app.services.evaluations.deterministic import (
    EVALUATOR_VERSION,
    EvalResult,
    field_accuracy,
    schema_validity,
)
from app.services.evaluations.generation import generation_similarity
from app.services.evaluations.judge import LLMJudge, criteria_for
from app.services.evaluations.qa import qa_correctness
from app.services.providers.base import GenerationParams, Message
from app.services.providers.registry import ProviderRegistry, generate_with_retry

# Below this the answer is treated as wrong rather than merely imperfect.
JUDGE_FAILURE_THRESHOLD = 0.7


def render_prompt(template: str, item: DatasetItem) -> str:
    return template.replace("{input}", item.input)


def deterministic_evaluator_for(task_type: TaskType) -> tuple[str, object]:
    """The deterministic evaluator suited to each task type.

    Everything except extraction previously fell through to exact_match, which
    scores a correct paraphrase as zero and is close to useless for free-form
    text.
    """
    return {
        TaskType.EXTRACTION: ("field_accuracy", field_accuracy),
        TaskType.CLASSIFICATION: ("classification_accuracy", classification_accuracy),
        TaskType.GENERATION: ("generation_similarity", generation_similarity),
        TaskType.QUESTION_ANSWERING: ("qa_correctness", qa_correctness),
    }[task_type]


# Evaluators that need the dataset item's input and metadata, not just the
# expected output — groundedness has to see the context it is grounding against.
_CONTEXT_AWARE = {"qa_correctness"}


class ExperimentRunner:
    def __init__(
        self,
        registry: ProviderRegistry,
        judge: LLMJudge | None = None,
        max_concurrency: int = 8,
        max_retries: int = 3,
    ) -> None:
        self._registry = registry
        self._judge = judge
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries

    async def run_configuration(
        self,
        *,
        experiment_id: uuid.UUID,
        configuration: Configuration,
        items: list[DatasetItem],
        task_type: TaskType,
        judge_provider: str | None = None,
        judge_model: str | None = None,
    ) -> list[ExperimentRun]:
        tasks = [
            self._run_case(
                experiment_id=experiment_id,
                configuration=configuration,
                item=item,
                task_type=task_type,
                judge_provider=judge_provider,
                judge_model=judge_model,
            )
            for item in items
        ]
        return list(await asyncio.gather(*tasks))

    async def _run_case(
        self,
        *,
        experiment_id: uuid.UUID,
        configuration: Configuration,
        item: DatasetItem,
        task_type: TaskType,
        judge_provider: str | None,
        judge_model: str | None,
    ) -> ExperimentRun:
        async with self._semaphore:
            run = ExperimentRun(
                experiment_id=experiment_id,
                configuration_id=configuration.id,
                dataset_item_id=item.id,
                status=RunStatus.SUCCESS,
            )
            prompt = render_prompt(configuration.prompt_template, item)
            params = GenerationParams(
                model=configuration.model,
                max_tokens=configuration.max_tokens,
                system=configuration.system_prompt,
                json_mode=configuration.output_format == OutputFormat.JSON,
                json_schema=configuration.output_schema,
                temperature=configuration.temperature,
                effort=configuration.effort,
            )

            try:
                provider = self._registry.get(configuration.provider)
                response, retries = await generate_with_retry(
                    provider, [Message(role="user", content=prompt)], params, self._max_retries
                )
            except RateLimitError as exc:
                return self._failed_run(run, RunStatus.RATE_LIMITED, str(exc))
            except ProviderTimeoutError as exc:
                return self._failed_run(run, RunStatus.TIMEOUT, str(exc))
            except ProviderError as exc:
                return self._failed_run(run, RunStatus.FAILED, str(exc))

            run.retry_count = retries
            run.raw_output = response.content
            run.latency_ms = response.latency_ms
            run.input_tokens = response.input_tokens
            run.output_tokens = response.output_tokens
            run.estimated_cost = response.estimated_cost
            run.finish_reason = response.finish_reason

            evaluator_name, evaluator_fn = deterministic_evaluator_for(task_type)
            if evaluator_name in _CONTEXT_AWARE:
                result: EvalResult = evaluator_fn(  # type: ignore[operator]
                    response.content,
                    item.expected_output,
                    item.input,
                    item.item_metadata,
                )
            else:
                result = evaluator_fn(response.content, item.expected_output)  # type: ignore[operator]

            unparseable = any(c is FailureCategory.INVALID_JSON for c, _ in result.failures)
            if unparseable:
                run.status = RunStatus.INVALID_OUTPUT

            run.evaluations.append(
                Evaluation(
                    evaluator_type=EvaluatorType.DETERMINISTIC,
                    evaluator_name=evaluator_name,
                    evaluator_version=EVALUATOR_VERSION,
                    score=result.score,
                    criteria=result.criteria,
                    reason=result.reason,
                )
            )
            for category, detail in result.failures:
                run.failures.append(Failure(category=category, detail=detail[:4000]))

            if configuration.output_schema:
                self._add_schema_evaluation(
                    run, response.content, configuration.output_schema, unparseable
                )

            if self._judge and judge_provider and judge_model:
                await self._add_judge_evaluation(
                    run, configuration, item, judge_provider, judge_model, task_type
                )
            return run

    @staticmethod
    def _add_schema_evaluation(
        run: ExperimentRun,
        content: str,
        schema: dict,
        unparseable: bool,
    ) -> None:
        """Score conformance to the configuration's declared output schema.

        Diagnostic rather than primary: field accuracy answers "is it right",
        this answers "is it the shape we asked for". A model can produce a
        perfectly valid document with every value wrong, and the reverse.
        """
        result = schema_validity(content, schema)
        run.evaluations.append(
            Evaluation(
                evaluator_type=EvaluatorType.DETERMINISTIC,
                evaluator_name="schema_validity",
                evaluator_version=EVALUATOR_VERSION,
                score=result.score,
                criteria=result.criteria,
                reason=result.reason,
            )
        )
        if unparseable:
            # The primary evaluator already recorded the parse failure; adding
            # it again would double-count one problem in the failure breakdown.
            return
        for category, detail in result.failures:
            run.failures.append(Failure(category=category, detail=detail[:4000]))

    async def _add_judge_evaluation(
        self,
        run: ExperimentRun,
        configuration: Configuration,
        item: DatasetItem,
        judge_provider: str,
        judge_model: str,
        task_type: TaskType,
    ) -> None:
        assert self._judge is not None
        try:
            judged = await self._judge.evaluate(
                task_input=item.input,
                expected=item.expected_output,
                actual=run.raw_output or "",
                judge_provider=judge_provider,  # type: ignore[arg-type]
                judge_model=judge_model,
                generator_provider=configuration.provider,
                generator_model=configuration.model,
                criteria=criteria_for(str(task_type)),
            )
        except ProviderError as exc:
            # Record the outage, but *not* as a judge score. Writing 0.0 here
            # said "this answer is worthless" when the truth was "nobody
            # graded it" — and because generation and question answering are
            # headlined by the judge, that zeroed entire experiments whose
            # answers were fine. Omitting the evaluation lets the primary
            # metric fall back to the deterministic evaluator.
            run.failures.append(
                Failure(
                    category=FailureCategory.API_ERROR,
                    detail=f"judge unavailable ({judge_model}): {str(exc)[:500]}",
                )
            )
            return

        run.evaluations.append(
            Evaluation(
                evaluator_type=EvaluatorType.LLM_JUDGE,
                evaluator_name="llm_judge",
                evaluator_model=judge_model,
                score=judged.score,
                criteria=judged.criteria,
                reason=judged.reason,
            )
        )
        if judged.score < JUDGE_FAILURE_THRESHOLD:
            run.failures.append(
                Failure(
                    category=FailureCategory.LOW_JUDGE_SCORE,
                    detail=(judged.reason or f"judge score {judged.score:.2f}")[:4000],
                )
            )

    @staticmethod
    def _failed_run(run: ExperimentRun, status: RunStatus, error: str) -> ExperimentRun:
        run.status = status
        run.error = error[:4000]
        run.failures.append(Failure(category=FailureCategory.API_ERROR, detail=error[:4000]))
        return run
