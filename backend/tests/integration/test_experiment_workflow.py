"""End-to-end workflow tests with providers faked.

These cover the milestone the platform exists to serve: run several
configurations over a dataset, score them, and pick a winner that provably
satisfies the stated constraints.
"""

import uuid

import pytest
from sqlalchemy import select

from app.core.enums import (
    ExperimentStatus,
    OutputFormat,
    ProviderName,
    RunStatus,
    TaskType,
)
from app.core.exceptions import DatasetValidationError
from app.models.dataset import Dataset, DatasetItem
from app.models.experiment import Configuration, Experiment
from app.models.run import ExperimentRun, Recommendation
from app.services.providers.registry import ProviderRegistry
from app.workflows.experiment_graph import ExperimentWorkflow
from tests.conftest import FakeProvider

INVOICES = [
    ("Invoice INV-001 total 100.00 EUR", {"invoice_number": "INV-001", "total": 100.0}),
    ("Invoice INV-002 total 250.50 EUR", {"invoice_number": "INV-002", "total": 250.5}),
    ("Invoice INV-003 total 75.25 EUR", {"invoice_number": "INV-003", "total": 75.25}),
    ("Invoice INV-004 total 900.00 EUR", {"invoice_number": "INV-004", "total": 900.0}),
]


async def seed_experiment(
    sessionmaker_,
    *,
    constraints: dict | None = None,
    priority: list[str] | None = None,
    task_type: TaskType = TaskType.EXTRACTION,
    configs: list[dict] | None = None,
) -> uuid.UUID:
    async with sessionmaker_() as session:
        dataset = Dataset(name="invoices", version="v1")
        dataset.items = [
            DatasetItem(input=text, expected_output=expected, item_metadata={})
            for text, expected in INVOICES
        ]
        session.add(dataset)
        await session.flush()

        experiment = Experiment(
            name="Invoice Extraction Benchmark",
            task_type=task_type,
            dataset_id=dataset.id,
            constraints=constraints or {},
            priority=priority or ["quality", "cost", "latency"],
        )
        experiment.configurations = [
            Configuration(
                name=c["name"],
                provider=c.get("provider", ProviderName.MOCK),
                model=c.get("model", "mock-model"),
                prompt_template="Extract JSON from: {input}",
                output_format=OutputFormat.JSON,
            )
            for c in (configs or [{"name": "config-a"}, {"name": "config-b"}])
        ]
        session.add(experiment)
        await session.commit()
        return experiment.id


def perfect_provider() -> FakeProvider:
    return FakeProvider(
        responses={
            text: f'{{"invoice_number": "{exp["invoice_number"]}", "total": {exp["total"]}}}'
            for text, exp in INVOICES
        },
        default="{}",
    )


def half_right_provider() -> FakeProvider:
    """Correct on the first two invoices, wrong on the rest."""
    responses = {}
    for index, (text, exp) in enumerate(INVOICES):
        if index < 2:
            responses[text] = (
                f'{{"invoice_number": "{exp["invoice_number"]}", "total": {exp["total"]}}}'
            )
        else:
            responses[text] = '{"invoice_number": "WRONG", "total": 0.0}'
    return FakeProvider(responses=responses, default="{}")


def build_workflow(
    sessionmaker_, providers: dict[ProviderName, FakeProvider]
) -> ExperimentWorkflow:
    registry = ProviderRegistry()
    for provider in providers.values():
        registry.register(provider)
    return ExperimentWorkflow(
        sessionmaker=sessionmaker_,
        registry=registry,
        max_concurrency=4,
        enable_judge=False,
    )


class TestHappyPath:
    async def test_runs_every_config_against_every_item(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        provider = perfect_provider()
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: provider})

        await workflow.run(experiment_id)

        async with sessionmaker_() as session:
            runs = (
                (
                    await session.execute(
                        select(ExperimentRun).where(ExperimentRun.experiment_id == experiment_id)
                    )
                )
                .scalars()
                .all()
            )

        # 2 configurations x 4 dataset items
        assert len(runs) == 8
        assert all(r.status == RunStatus.SUCCESS for r in runs)
        assert provider.calls  # the fake was actually exercised

    async def test_perfect_config_scores_one_and_wins(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_, constraints={"min_quality": 0.9})
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: perfect_provider()})

        state = await workflow.run(experiment_id)

        metrics = {m.configuration_name: m for m in state["metrics"]}
        assert all(m.quality_score == 1.0 for m in metrics.values())
        assert state["recommendation"]["configuration_id"] is not None

    async def test_experiment_is_marked_completed(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: perfect_provider()})

        await workflow.run(experiment_id)

        async with sessionmaker_() as session:
            experiment = await session.get(Experiment, experiment_id)
            assert experiment.status == ExperimentStatus.COMPLETED

    async def test_recommendation_is_persisted_with_a_metrics_snapshot(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: perfect_provider()})

        await workflow.run(experiment_id)

        async with sessionmaker_() as session:
            rec = (
                (
                    await session.execute(
                        select(Recommendation).where(Recommendation.experiment_id == experiment_id)
                    )
                )
                .scalars()
                .one()
            )

        assert rec.configuration_id is not None
        assert len(rec.metrics_snapshot["configurations"]) == 2
        assert rec.metrics_snapshot["ranking"]

    async def test_configurations_are_locked_once_the_run_starts(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: perfect_provider()})

        await workflow.run(experiment_id)

        async with sessionmaker_() as session:
            configs = (
                (
                    await session.execute(
                        select(Configuration).where(Configuration.experiment_id == experiment_id)
                    )
                )
                .scalars()
                .all()
            )
        # Reproducibility depends on configurations not changing after results exist.
        assert all(c.locked for c in configs)


class TestScoringDiscriminates:
    async def test_quality_score_reflects_partial_correctness(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: half_right_provider()})

        state = await workflow.run(experiment_id)

        # 2 of 4 items fully correct, the other 2 fully wrong -> 0.5
        for metrics in state["metrics"]:
            assert metrics.quality_score == pytest.approx(0.5)

    async def test_wrong_values_are_recorded_as_failures(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: half_right_provider()})

        state = await workflow.run(experiment_id)

        for metrics in state["metrics"]:
            assert metrics.failure_categories.get("wrong_value", 0) > 0

    async def test_invalid_json_is_categorized_and_flagged(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_)
        broken = FakeProvider(default="I could not find an invoice number.")
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: broken})

        state = await workflow.run(experiment_id)

        for metrics in state["metrics"]:
            assert metrics.quality_score == 0.0
            assert metrics.failure_categories.get("invalid_json") == 4
            assert metrics.status_counts.get(RunStatus.INVALID_OUTPUT.value) == 4


class TestConstraintsDriveTheWinner:
    async def test_cheaper_config_wins_when_cost_is_prioritized(self, sessionmaker_):
        experiment_id = await seed_experiment(
            sessionmaker_,
            priority=["cost", "quality"],
            configs=[
                {"name": "expensive", "provider": ProviderName.MOCK},
                {"name": "cheap", "provider": ProviderName.OPENAI},
            ],
        )
        # Both configurations are equally accurate; only price separates them.
        responses = perfect_provider().responses
        expensive_provider = FakeProvider(
            name=ProviderName.MOCK, responses=responses, default="{}", unit_cost=0.10
        )
        cheap_provider = FakeProvider(
            name=ProviderName.OPENAI, responses=responses, default="{}", unit_cost=0.001
        )

        workflow = build_workflow(
            sessionmaker_,
            {ProviderName.MOCK: expensive_provider, ProviderName.OPENAI: cheap_provider},
        )
        state = await workflow.run(experiment_id)

        winner_id = state["recommendation"]["configuration_id"]
        winner = next(m for m in state["metrics"] if m.configuration_id == winner_id)
        assert winner.configuration_name == "cheap"

    async def test_no_winner_when_quality_bar_is_unmet(self, sessionmaker_):
        experiment_id = await seed_experiment(sessionmaker_, constraints={"min_quality": 0.95})
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: half_right_provider()})

        state = await workflow.run(experiment_id)

        assert state["recommendation"]["configuration_id"] is None
        assert "No configuration satisfied" in state["recommendation"]["reason"]


class TestFailureHandling:
    async def test_provider_outage_is_recorded_not_swallowed(self, sessionmaker_):
        from app.core.exceptions import ProviderError

        experiment_id = await seed_experiment(sessionmaker_)
        broken = FakeProvider(error=ProviderError("upstream exploded"))
        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: broken})

        state = await workflow.run(experiment_id)

        async with sessionmaker_() as session:
            runs = (
                (
                    await session.execute(
                        select(ExperimentRun).where(ExperimentRun.experiment_id == experiment_id)
                    )
                )
                .scalars()
                .all()
            )

        assert all(r.status == RunStatus.FAILED for r in runs)
        assert all("upstream exploded" in (r.error or "") for r in runs)
        # A config that never answered must score zero, not be quietly excluded.
        assert all(m.quality_score == 0.0 for m in state["metrics"])
        assert all(m.failure_rate == 1.0 for m in state["metrics"])

    async def test_empty_dataset_is_rejected(self, sessionmaker_):
        async with sessionmaker_() as session:
            dataset = Dataset(name="empty", version="v1")
            session.add(dataset)
            await session.flush()
            experiment = Experiment(
                name="empty", task_type=TaskType.EXTRACTION, dataset_id=dataset.id
            )
            experiment.configurations = [
                Configuration(
                    name="c",
                    provider=ProviderName.MOCK,
                    model="m",
                    prompt_template="{input}",
                )
            ]
            session.add(experiment)
            await session.commit()
            experiment_id = experiment.id

        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: perfect_provider()})
        with pytest.raises(DatasetValidationError, match="empty"):
            await workflow.run(experiment_id)

    async def test_extraction_dataset_requires_object_expected_output(self, sessionmaker_):
        async with sessionmaker_() as session:
            dataset = Dataset(name="bad", version="v1")
            dataset.items = [
                DatasetItem(input="something", expected_output="a bare string", item_metadata={})
            ]
            session.add(dataset)
            await session.flush()
            experiment = Experiment(
                name="bad", task_type=TaskType.EXTRACTION, dataset_id=dataset.id
            )
            experiment.configurations = [
                Configuration(
                    name="c",
                    provider=ProviderName.MOCK,
                    model="m",
                    prompt_template="{input}",
                )
            ]
            session.add(experiment)
            await session.commit()
            experiment_id = experiment.id

        workflow = build_workflow(sessionmaker_, {ProviderName.MOCK: perfect_provider()})
        with pytest.raises(DatasetValidationError, match="expected_output"):
            await workflow.run(experiment_id)
