"""Schema-validity scoring and primary-metric selection.

A configuration's declared output schema used to affect only the API request; it
was never scored. These cover the wiring, and the ordering hazard that comes
with having a second deterministic evaluator on a run.
"""

import uuid

import pytest

from app.core.enums import EvaluatorType, FailureCategory, RunStatus
from app.models.run import Evaluation, ExperimentRun
from app.services.evaluations.deterministic import PRIMARY_EVALUATORS
from app.services.experiments.metrics import aggregate_configuration
from app.services.experiments.runner import ExperimentRunner

SCHEMA = {
    "type": "object",
    "properties": {"invoice_number": {"type": "string"}, "total": {"type": "number"}},
    "required": ["invoice_number", "total"],
}


def make_run(**kwargs) -> ExperimentRun:
    # Numeric columns declare defaults that SQLAlchemy applies at INSERT, so a
    # transient instance would carry None and break aggregation on arithmetic
    # rather than on the behaviour under test.
    fields = {
        "latency_ms": 100.0,
        "input_tokens": 10,
        "output_tokens": 5,
        "estimated_cost": 0.0,
        "retry_count": 0,
    } | kwargs
    run = ExperimentRun(
        experiment_id=uuid.uuid4(),
        configuration_id=uuid.uuid4(),
        dataset_item_id=uuid.uuid4(),
        status=RunStatus.SUCCESS,
        **fields,
    )
    run.evaluations = []
    run.failures = []
    return run


def evaluation(name: str, score: float, judge: bool = False) -> Evaluation:
    return Evaluation(
        evaluator_type=EvaluatorType.LLM_JUDGE if judge else EvaluatorType.DETERMINISTIC,
        evaluator_name=name,
        score=score,
        criteria={},
    )


class TestSchemaEvaluationIsRecorded:
    def test_conforming_output_scores_one(self):
        run = make_run()
        ExperimentRunner._add_schema_evaluation(
            run, '{"invoice_number": "INV-1", "total": 10.0}', SCHEMA, unparseable=False
        )
        schema_eval = next(e for e in run.evaluations if e.evaluator_name == "schema_validity")
        assert schema_eval.score == 1.0
        assert run.failures == []

    def test_wrong_type_is_a_schema_violation(self):
        run = make_run()
        # Parses fine, every field present — but `total` is a string.
        ExperimentRunner._add_schema_evaluation(
            run, '{"invoice_number": "INV-1", "total": "ten"}', SCHEMA, unparseable=False
        )
        schema_eval = next(e for e in run.evaluations if e.evaluator_name == "schema_validity")
        assert schema_eval.score == 0.0
        assert len(run.failures) == 1

    def test_missing_required_field_is_a_violation(self):
        run = make_run()
        ExperimentRunner._add_schema_evaluation(
            run, '{"invoice_number": "INV-1"}', SCHEMA, unparseable=False
        )
        assert run.failures[0].category is FailureCategory.SCHEMA_VIOLATION

    def test_unparseable_output_is_not_double_counted(self):
        run = make_run()
        # The primary evaluator already logged the parse failure upstream.
        ExperimentRunner._add_schema_evaluation(run, "not json at all", SCHEMA, unparseable=True)

        assert any(e.evaluator_name == "schema_validity" for e in run.evaluations)
        # Evaluation still recorded, but no duplicate failure row.
        assert run.failures == []


class TestPrimaryMetricSelection:
    """The headline score must not depend on evaluation ordering."""

    @pytest.mark.parametrize("reverse", [False, True])
    def test_schema_validity_never_becomes_the_primary_score(self, reverse):
        run = make_run()
        evals = [evaluation("field_accuracy", 0.5), evaluation("schema_validity", 1.0)]
        run.evaluations = list(reversed(evals)) if reverse else evals

        metrics = aggregate_configuration("c1", "cfg", [run])

        # 0.5 either way — the database gives no ordering guarantee, so the
        # reversed case is the one that would previously have reported 1.0.
        assert metrics.quality_score == 0.5

    @pytest.mark.parametrize("reverse", [False, True])
    def test_judge_never_becomes_the_primary_score(self, reverse):
        run = make_run()
        evals = [evaluation("field_accuracy", 0.5), evaluation("llm_judge", 1.0, judge=True)]
        run.evaluations = list(reversed(evals)) if reverse else evals

        assert aggregate_configuration("c1", "cfg", [run]).quality_score == 0.5

    def test_judge_is_used_when_nothing_deterministic_ran(self):
        run = make_run()
        run.evaluations = [evaluation("llm_judge", 0.8, judge=True)]
        # A generation task judged only by an LLM still needs a score.
        assert aggregate_configuration("c1", "cfg", [run]).quality_score == 0.8

    def test_primary_set_matches_the_evaluators_the_runner_uses(self):
        from app.core.enums import TaskType
        from app.services.experiments.runner import deterministic_evaluator_for

        # Guards against adding a task type whose evaluator is not eligible to
        # be primary, which would silently fall through to the judge.
        for task_type in TaskType:
            name, _ = deterministic_evaluator_for(task_type)
            assert name in PRIMARY_EVALUATORS, task_type
