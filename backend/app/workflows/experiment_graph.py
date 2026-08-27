"""LangGraph orchestration for an experiment.

Nodes are deliberately thin: each one calls into a service and writes its result
back into state. All scoring, aggregation and selection logic lives in
app/services, so the graph stays a readable description of the pipeline.
"""

import asyncio
import logging
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.enums import ExperimentStatus, ProviderName, TaskType
from app.core.exceptions import DatasetValidationError, ProviderError
from app.models.dataset import DatasetItem
from app.models.experiment import Configuration, Experiment
from app.models.run import ExperimentRun, Recommendation
from app.services.evaluations.judge import LLMJudge, default_judge_for
from app.services.experiments.metrics import ConfigurationMetrics, aggregate_configuration
from app.services.experiments.recommendation import recommend
from app.services.experiments.runner import ExperimentRunner
from app.services.providers.registry import ProviderRegistry

logger = logging.getLogger(__name__)


def _merge(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


class ExperimentState(TypedDict, total=False):
    experiment_id: str
    dataset_id: str
    task_type: str
    items: list[DatasetItem]
    configurations: list[Configuration]
    judge: tuple[str, str] | None
    metrics: list[ConfigurationMetrics]
    recommendation: dict[str, Any] | None
    context: Annotated[dict[str, Any], _merge]


class ExperimentWorkflow:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        registry: ProviderRegistry,
        max_concurrency: int = 8,
        max_retries: int = 3,
        enable_judge: bool = True,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._registry = registry
        self._max_concurrency = max_concurrency
        self._max_retries = max_retries
        self._enable_judge = enable_judge
        self._graph = self._build()

    def _build(self):
        graph = StateGraph(ExperimentState)
        graph.add_node("load_dataset", self.load_dataset)
        graph.add_node("validate_dataset", self.validate_dataset)
        graph.add_node("load_configurations", self.load_configurations)
        graph.add_node("run_experiments", self.run_experiments)
        graph.add_node("aggregate_metrics", self.aggregate_metrics)
        graph.add_node("generate_recommendation", self.generate_recommendation)

        graph.add_edge(START, "load_dataset")
        graph.add_edge("load_dataset", "validate_dataset")
        graph.add_edge("validate_dataset", "load_configurations")
        graph.add_edge("load_configurations", "run_experiments")
        graph.add_edge("run_experiments", "aggregate_metrics")
        graph.add_edge("aggregate_metrics", "generate_recommendation")
        graph.add_edge("generate_recommendation", END)
        return graph.compile()

    async def run(self, experiment_id: uuid.UUID) -> ExperimentState:
        async with self._sessionmaker() as session:
            experiment = await session.get(Experiment, experiment_id)
            if experiment is None:
                raise DatasetValidationError(f"experiment {experiment_id} not found")
            initial: ExperimentState = {
                "experiment_id": str(experiment.id),
                "dataset_id": str(experiment.dataset_id),
                "task_type": experiment.task_type,
                "context": {},
            }
        return await self._graph.ainvoke(initial)

    # --- nodes -------------------------------------------------------------

    async def load_dataset(self, state: ExperimentState) -> ExperimentState:
        async with self._sessionmaker() as session:
            result = await session.execute(
                select(DatasetItem).where(DatasetItem.dataset_id == uuid.UUID(state["dataset_id"]))
            )
            items = list(result.scalars().all())
        return {"items": items, "context": {"dataset_size": len(items)}}

    async def validate_dataset(self, state: ExperimentState) -> ExperimentState:
        items = state["items"]
        if not items:
            raise DatasetValidationError("dataset is empty")

        task_type = TaskType(state["task_type"])
        if task_type == TaskType.EXTRACTION:
            bad = [i.id for i in items if not isinstance(i.expected_output, dict)]
            if bad:
                raise DatasetValidationError(
                    f"{len(bad)} item(s) have a non-object expected_output, "
                    "which extraction scoring requires"
                )
        missing_input = [i.id for i in items if not (i.input or "").strip()]
        if missing_input:
            raise DatasetValidationError(f"{len(missing_input)} item(s) have an empty input")
        return {"context": {"dataset_validated": True}}

    async def load_configurations(self, state: ExperimentState) -> ExperimentState:
        experiment_id = uuid.UUID(state["experiment_id"])
        async with self._sessionmaker() as session:
            experiment = await session.get(Experiment, experiment_id)
            result = await session.execute(
                select(Configuration).where(Configuration.experiment_id == experiment_id)
            )
            configurations = list(result.scalars().all())
            if not configurations:
                raise DatasetValidationError("experiment has no configurations")

            # Freeze configurations so results stay reproducible.
            for configuration in configurations:
                configuration.locked = True
            await session.commit()

            judge: tuple[str, str] | None = None
            if self._enable_judge:
                if experiment and experiment.judge_provider and experiment.judge_model:
                    judge = (experiment.judge_provider, experiment.judge_model)
                else:
                    available = self._available_providers()
                    if available:
                        try:
                            provider, model = default_judge_for(
                                configurations[0].provider,
                                configurations[0].model,
                                available,
                            )
                            judge = (provider.value, model)
                        except ProviderError:
                            # No model available that is not the one under
                            # test. Run without a judge rather than with one
                            # that will refuse every case; the deterministic
                            # evaluator then carries the score.
                            logger.warning(
                                "No independent judge available for %s/%s; running without one.",
                                configurations[0].provider,
                                configurations[0].model,
                            )

        return {
            "configurations": configurations,
            "judge": judge,
            "context": {"configuration_count": len(configurations), "judge": judge},
        }

    def _available_providers(self) -> set[ProviderName]:
        from app.core.config import get_settings

        settings = get_settings()
        available: set[ProviderName] = set()
        if settings.anthropic_api_key:
            available.add(ProviderName.ANTHROPIC)
        if settings.openai_api_key:
            available.add(ProviderName.OPENAI)
        return available

    async def run_experiments(self, state: ExperimentState) -> ExperimentState:
        judge = state.get("judge")
        runner = ExperimentRunner(
            registry=self._registry,
            judge=LLMJudge(self._registry) if judge else None,
            max_concurrency=self._max_concurrency,
            max_retries=self._max_retries,
        )
        experiment_id = uuid.UUID(state["experiment_id"])
        task_type = TaskType(state["task_type"])
        judge_provider, judge_model = judge if judge else (None, None)

        # Configurations run concurrently; the runner's semaphore is shared
        # across them so the global concurrency cap is respected.
        results = await asyncio.gather(
            *(
                runner.run_configuration(
                    experiment_id=experiment_id,
                    configuration=configuration,
                    items=state["items"],
                    task_type=task_type,
                    judge_provider=judge_provider,
                    judge_model=judge_model,
                )
                for configuration in state["configurations"]
            )
        )
        runs = [run for batch in results for run in batch]

        async with self._sessionmaker() as session:
            session.add_all(runs)
            await session.commit()

        return {"context": {"run_count": len(runs)}}

    async def aggregate_metrics(self, state: ExperimentState) -> ExperimentState:
        """Aggregate from the persisted rows rather than the in-memory runs.

        Reading back what was actually stored keeps ORM instances inside a live
        session (their evaluations/failures load eagerly) and means the reported
        metrics describe the data a user can later query, not a parallel copy.
        """
        experiment_id = uuid.UUID(state["experiment_id"])
        async with self._sessionmaker() as session:
            result = await session.execute(
                select(ExperimentRun).where(ExperimentRun.experiment_id == experiment_id)
            )
            runs = list(result.scalars().all())

            by_config: dict[uuid.UUID, list[ExperimentRun]] = {}
            for run in runs:
                by_config.setdefault(run.configuration_id, []).append(run)

            metrics = [
                aggregate_configuration(
                    str(configuration.id),
                    configuration.name,
                    by_config.get(configuration.id, []),
                    task_type=state["task_type"],
                )
                for configuration in state["configurations"]
            ]
        return {"metrics": metrics}

    async def generate_recommendation(self, state: ExperimentState) -> ExperimentState:
        experiment_id = uuid.UUID(state["experiment_id"])
        async with self._sessionmaker() as session:
            experiment = await session.get(Experiment, experiment_id)
            assert experiment is not None
            result = recommend(state["metrics"], experiment.constraints, experiment.priority)

            snapshot = {
                "configurations": [m.__dict__ for m in state["metrics"]],
                "ranking": result.ranked_configuration_ids,
                "constraint_checks": [c.__dict__ for c in result.constraint_checks],
            }
            session.add(
                Recommendation(
                    experiment_id=experiment_id,
                    configuration_id=(
                        uuid.UUID(result.configuration_id) if result.configuration_id else None
                    ),
                    reason=result.reason,
                    metrics_snapshot=snapshot,
                )
            )
            experiment.status = ExperimentStatus.COMPLETED
            await session.commit()

        return {
            "recommendation": {
                "configuration_id": result.configuration_id,
                "reason": result.reason,
            }
        }
