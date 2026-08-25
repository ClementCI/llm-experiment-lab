import uuid
from typing import Any

from sqlalchemy import Float, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.core.enums import EvaluatorType, FailureCategory, RunStatus
from app.db.base import Base, TimestampMixin, enum_column


class ExperimentRun(Base, TimestampMixin):
    __tablename__ = "experiment_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    configuration_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("configurations.id", ondelete="CASCADE"), index=True
    )
    dataset_item_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_items.id"), index=True)

    raw_output: Mapped[str | None] = mapped_column(String, default=None)
    parsed_output: Mapped[Any | None] = mapped_column(JSON, default=None)

    status: Mapped[RunStatus] = mapped_column(enum_column(RunStatus, 30))
    error: Mapped[str | None] = mapped_column(String(4000), default=None)
    retry_count: Mapped[int] = mapped_column(default=0)

    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    finish_reason: Mapped[str | None] = mapped_column(String(60), default=None)

    evaluations: Mapped[list["Evaluation"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", lazy="selectin"
    )
    failures: Mapped[list["Failure"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", lazy="selectin"
    )


class Evaluation(Base, TimestampMixin):
    __tablename__ = "evaluations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("experiment_runs.id", ondelete="CASCADE"), index=True
    )
    evaluator_type: Mapped[EvaluatorType] = mapped_column(enum_column(EvaluatorType, 30))
    evaluator_name: Mapped[str] = mapped_column(String(120))
    evaluator_version: Mapped[str] = mapped_column(String(30), default="v1")
    evaluator_model: Mapped[str | None] = mapped_column(String(120), default=None)

    score: Mapped[float] = mapped_column(Float)
    criteria: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    reason: Mapped[str | None] = mapped_column(String(4000), default=None)

    run: Mapped[ExperimentRun] = relationship(back_populates="evaluations")


class Failure(Base, TimestampMixin):
    __tablename__ = "failures"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("experiment_runs.id", ondelete="CASCADE"), index=True
    )
    category: Mapped[FailureCategory] = mapped_column(enum_column(FailureCategory, 50))
    detail: Mapped[str | None] = mapped_column(String(4000), default=None)

    run: Mapped[ExperimentRun] = relationship(back_populates="failures")


class Recommendation(Base, TimestampMixin):
    __tablename__ = "recommendations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    configuration_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("configurations.id"), default=None
    )
    reason: Mapped[str] = mapped_column(String(8000))
    metrics_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
