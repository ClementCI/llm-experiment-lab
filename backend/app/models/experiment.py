import uuid
from typing import Any

from sqlalchemy import Float, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.core.enums import ExperimentStatus, OutputFormat, ProviderName, TaskType
from app.db.base import Base, TimestampMixin, enum_column


class Experiment(Base, TimestampMixin):
    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(String(2000), default=None)
    task_type: Mapped[TaskType] = mapped_column(enum_column(TaskType, 50))
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id"), index=True)
    status: Mapped[ExperimentStatus] = mapped_column(
        enum_column(ExperimentStatus, 30), default=ExperimentStatus.CREATED
    )
    error: Mapped[str | None] = mapped_column(String(4000), default=None)

    # e.g. {"min_quality": 0.95, "max_cost_per_request": 0.03, "max_p95_latency_s": 2.5}
    constraints: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # Ranking priority, e.g. ["quality", "cost", "latency"]
    priority: Mapped[list[str]] = mapped_column(
        JSON, default=lambda: ["quality", "cost", "latency"]
    )

    judge_provider: Mapped[ProviderName | None] = mapped_column(
        enum_column(ProviderName, 30), default=None
    )
    judge_model: Mapped[str | None] = mapped_column(String(120), default=None)

    configurations: Mapped[list["Configuration"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan", lazy="selectin"
    )


class Configuration(Base, TimestampMixin):
    __tablename__ = "configurations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))

    provider: Mapped[ProviderName] = mapped_column(enum_column(ProviderName, 30))
    model: Mapped[str] = mapped_column(String(120))
    max_tokens: Mapped[int] = mapped_column(default=1024)
    # Only one of these applies per provider: OpenAI takes temperature,
    # Anthropic takes effort. See pricing.PROVIDERS_SUPPORTING_*.
    temperature: Mapped[float] = mapped_column(Float, default=0.0)
    effort: Mapped[str | None] = mapped_column(String(20), default=None)

    prompt_version: Mapped[str] = mapped_column(String(50), default="v1")
    system_prompt: Mapped[str | None] = mapped_column(String, default=None)
    prompt_template: Mapped[str] = mapped_column(String)

    output_format: Mapped[OutputFormat] = mapped_column(
        enum_column(OutputFormat, 30), default=OutputFormat.TEXT
    )
    output_schema: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)

    locked: Mapped[bool] = mapped_column(default=False)

    experiment: Mapped[Experiment] = relationship(back_populates="configurations")
