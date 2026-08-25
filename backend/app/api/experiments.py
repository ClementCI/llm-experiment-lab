import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.enums import ExperimentStatus
from app.db.session import get_session, get_sessionmaker
from app.models.dataset import Dataset, DatasetItem
from app.models.experiment import Configuration, Experiment
from app.models.run import ExperimentRun, Recommendation
from app.schemas.experiment import (
    ConfigurationMetricsOut,
    ConfigurationOut,
    ExperimentCreate,
    ExperimentOut,
    ExperimentResults,
    FailureOut,
    RecommendationOut,
    RunOut,
)
from app.services.providers.registry import get_registry
from app.workflows.experiment_graph import ExperimentWorkflow

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("", response_model=ExperimentOut, status_code=status.HTTP_201_CREATED)
async def create_experiment(
    payload: ExperimentCreate, session: AsyncSession = Depends(get_session)
) -> Experiment:
    dataset = await session.get(Dataset, payload.dataset_id)
    if dataset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "dataset not found")

    experiment = Experiment(
        name=payload.name,
        description=payload.description,
        task_type=payload.task_type,
        dataset_id=payload.dataset_id,
        constraints=payload.constraints.model_dump(exclude_none=True),
        priority=payload.priority,
        judge_provider=payload.judge_provider,
        judge_model=payload.judge_model,
    )
    experiment.configurations = [
        Configuration(**config.model_dump()) for config in payload.configurations
    ]
    session.add(experiment)
    await session.commit()
    await session.refresh(experiment)
    return experiment


@router.get("", response_model=list[ExperimentOut])
async def list_experiments(session: AsyncSession = Depends(get_session)) -> list[Experiment]:
    result = await session.execute(select(Experiment).order_by(Experiment.created_at.desc()))
    return list(result.scalars().all())


@router.get("/{experiment_id}", response_model=ExperimentOut)
async def get_experiment(
    experiment_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> Experiment:
    experiment = await session.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "experiment not found")
    return experiment


async def _execute_experiment(experiment_id: uuid.UUID) -> None:
    settings = get_settings()
    sessionmaker = get_sessionmaker()
    workflow = ExperimentWorkflow(
        sessionmaker=sessionmaker,
        registry=get_registry(),
        max_concurrency=settings.max_concurrency,
        max_retries=settings.max_retries,
    )
    try:
        await workflow.run(experiment_id)
    except Exception as exc:  # noqa: BLE001 - persist the failure, never swallow it
        async with sessionmaker() as session:
            experiment = await session.get(Experiment, experiment_id)
            if experiment is not None:
                experiment.status = ExperimentStatus.FAILED
                experiment.error = str(exc)[:4000]
                await session.commit()


@router.post("/{experiment_id}/run", status_code=status.HTTP_202_ACCEPTED)
async def run_experiment(
    experiment_id: uuid.UUID,
    background: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
) -> dict[str, str]:
    experiment = await session.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "experiment not found")
    if experiment.status == ExperimentStatus.RUNNING:
        raise HTTPException(status.HTTP_409_CONFLICT, "experiment is already running")

    experiment.status = ExperimentStatus.RUNNING
    experiment.error = None
    await session.commit()

    background.add_task(_execute_experiment, experiment_id)
    return {"experiment_id": str(experiment_id), "status": ExperimentStatus.RUNNING}


@router.get("/{experiment_id}/configurations", response_model=list[ConfigurationOut])
async def list_configurations(
    experiment_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> list[Configuration]:
    result = await session.execute(
        select(Configuration).where(Configuration.experiment_id == experiment_id)
    )
    return list(result.scalars().all())


@router.get("/{experiment_id}/runs", response_model=list[RunOut])
async def list_runs(
    experiment_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> list[ExperimentRun]:
    result = await session.execute(
        select(ExperimentRun).where(ExperimentRun.experiment_id == experiment_id)
    )
    return list(result.scalars().all())


@router.get("/{experiment_id}/results", response_model=ExperimentResults)
async def get_results(
    experiment_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> ExperimentResults:
    experiment = await session.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "experiment not found")

    result = await session.execute(
        select(Recommendation)
        .where(Recommendation.experiment_id == experiment_id)
        .order_by(Recommendation.created_at.desc())
    )
    latest = result.scalars().first()

    metrics: list[ConfigurationMetricsOut] = []
    recommendation: RecommendationOut | None = None
    if latest is not None:
        metrics = [
            ConfigurationMetricsOut(**entry)
            for entry in latest.metrics_snapshot.get("configurations", [])
        ]
        recommendation = RecommendationOut(
            configuration_id=latest.configuration_id,
            reason=latest.reason,
            metrics_snapshot=latest.metrics_snapshot,
            created_at=latest.created_at,
        )

    return ExperimentResults(
        experiment_id=experiment_id,
        status=experiment.status,
        metrics=metrics,
        recommendation=recommendation,
    )


@router.get("/{experiment_id}/failures", response_model=list[FailureOut])
async def get_failures(
    experiment_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> list[FailureOut]:
    result = await session.execute(
        select(ExperimentRun, DatasetItem)
        .join(DatasetItem, DatasetItem.id == ExperimentRun.dataset_item_id)
        .where(ExperimentRun.experiment_id == experiment_id)
    )
    failures: list[FailureOut] = []
    for run, item in result.all():
        failures.extend(
            FailureOut(
                run_id=run.id,
                configuration_id=run.configuration_id,
                category=failure.category.value,
                detail=failure.detail,
                input=item.input,
                expected_output=item.expected_output,
                actual_output=run.raw_output,
            )
            for failure in run.failures
        )
    return failures
