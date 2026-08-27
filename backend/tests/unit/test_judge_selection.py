"""Automatic judge selection, and what happens when no judge can run.

Both are regression tests for the same incident: creating a question-answering
experiment through the UI with only an OpenAI key produced 0% for every case.
Selection returned the generator's own model, the judge refused to grade itself,
and the refusal was recorded as a zero score on a judge-headlined task.
"""

import uuid

import pytest

from app.core.enums import EvaluatorType, FailureCategory, ProviderName, RunStatus
from app.core.exceptions import ProviderError
from app.models.run import Evaluation, ExperimentRun
from app.services.evaluations.judge import default_judge_for
from app.services.experiments.metrics import aggregate_configuration

BOTH = {ProviderName.ANTHROPIC, ProviderName.OPENAI}
OPENAI_ONLY = {ProviderName.OPENAI}
ANTHROPIC_ONLY = {ProviderName.ANTHROPIC}


class TestJudgeIsNeverTheModelUnderTest:
    @pytest.mark.parametrize(
        ("provider", "model", "available"),
        [
            (ProviderName.OPENAI, "gpt-4o-mini", OPENAI_ONLY),
            (ProviderName.OPENAI, "gpt-4o", OPENAI_ONLY),
            (ProviderName.OPENAI, "gpt-4.1", OPENAI_ONLY),
            (ProviderName.ANTHROPIC, "claude-haiku-4-5", ANTHROPIC_ONLY),
            (ProviderName.ANTHROPIC, "claude-sonnet-4-6", ANTHROPIC_ONLY),
            (ProviderName.OPENAI, "gpt-4o-mini", BOTH),
            (ProviderName.ANTHROPIC, "claude-haiku-4-5", BOTH),
        ],
    )
    def test_selection_differs_from_the_generator(self, provider, model, available):
        judge_provider, judge_model = default_judge_for(provider, model, available)
        assert (judge_provider, judge_model) != (provider, model)

    def test_the_ui_default_pairing_resolves(self):
        # gpt-4o-mini with only an OpenAI key: the exact combination the
        # creation form produces, and the one that used to return itself.
        assert default_judge_for(ProviderName.OPENAI, "gpt-4o-mini", OPENAI_ONLY) == (
            ProviderName.OPENAI,
            "gpt-4o",
        )

    def test_a_different_provider_is_preferred_over_a_different_model(self):
        # Independence across providers beats independence within one.
        judge_provider, _ = default_judge_for(ProviderName.OPENAI, "gpt-4o-mini", BOTH)
        assert judge_provider is ProviderName.ANTHROPIC

    def test_raises_when_no_independent_judge_exists(self):
        with pytest.raises(ProviderError, match="no judge available"):
            default_judge_for(ProviderName.MOCK, "rule-based-v1", set())


class TestUnavailableJudgeDoesNotZeroTheExperiment:
    """An ungraded answer is not a bad answer."""

    def _run(self, evaluations: list[Evaluation]) -> ExperimentRun:
        run = ExperimentRun(
            experiment_id=uuid.uuid4(),
            configuration_id=uuid.uuid4(),
            dataset_item_id=uuid.uuid4(),
            status=RunStatus.SUCCESS,
            latency_ms=100.0,
            input_tokens=10,
            output_tokens=5,
            estimated_cost=0.0,
            retry_count=0,
        )
        run.evaluations = evaluations
        run.failures = []
        return run

    def test_missing_judge_falls_back_to_the_deterministic_score(self):
        run = self._run(
            [
                Evaluation(
                    evaluator_type=EvaluatorType.DETERMINISTIC,
                    evaluator_name="qa_correctness",
                    score=0.9,
                    criteria={},
                )
            ]
        )
        metrics = aggregate_configuration("c", "cfg", [run], task_type="question_answering")

        # Question answering prefers the judge, but there is none — so the
        # deterministic evaluator carries the score rather than reporting 0.
        assert metrics.quality_score == 0.9
        assert metrics.primary_evaluator == "qa_correctness"

    def test_a_present_judge_still_takes_precedence(self):
        run = self._run(
            [
                Evaluation(
                    evaluator_type=EvaluatorType.DETERMINISTIC,
                    evaluator_name="qa_correctness",
                    score=0.4,
                    criteria={},
                ),
                Evaluation(
                    evaluator_type=EvaluatorType.LLM_JUDGE,
                    evaluator_name="llm_judge",
                    score=0.95,
                    criteria={},
                ),
            ]
        )
        metrics = aggregate_configuration("c", "cfg", [run], task_type="question_answering")
        assert metrics.quality_score == 0.95
        assert metrics.primary_evaluator == "llm_judge"


class TestJudgeOutageIsVisible:
    async def test_outage_is_recorded_as_a_failure_not_a_score(self, monkeypatch):
        from app.services.experiments.runner import ExperimentRunner

        run = ExperimentRun(
            experiment_id=uuid.uuid4(),
            configuration_id=uuid.uuid4(),
            dataset_item_id=uuid.uuid4(),
            status=RunStatus.SUCCESS,
        )
        run.evaluations = []
        run.failures = []
        run.raw_output = "an answer"

        class BrokenJudge:
            async def evaluate(self, **_):
                raise ProviderError("judge must differ from the configuration under test")

        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner._judge = BrokenJudge()

        from app.core.enums import TaskType
        from app.models.dataset import DatasetItem
        from app.models.experiment import Configuration

        item = DatasetItem(input="q", expected_output="a", item_metadata={})
        configuration = Configuration(
            name="c",
            provider=ProviderName.OPENAI,
            model="gpt-4o-mini",
            prompt_template="{input}",
        )

        await runner._add_judge_evaluation(
            run, configuration, item, "openai", "gpt-4o-mini", TaskType.QUESTION_ANSWERING
        )

        # No judge evaluation, so nothing claims the answer scored zero...
        assert not any(e.evaluator_name == "llm_judge" for e in run.evaluations)
        # ...but the outage is still reported rather than swallowed.
        assert run.failures[0].category is FailureCategory.API_ERROR
        assert "judge unavailable" in run.failures[0].detail
