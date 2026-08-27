import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.enums import (
    ExperimentStatus,
    OutputFormat,
    ProviderName,
    RunStatus,
    TaskType,
)
from app.services.experiments.recommendation import VALID_PRIORITIES
from app.services.providers.pricing import (
    EFFORT_LEVELS,
    PROVIDERS_SUPPORTING_EFFORT,
    PROVIDERS_SUPPORTING_TEMPERATURE,
)


class ExperimentConstraints(BaseModel):
    min_quality: float | None = Field(default=None, ge=0, le=1)
    max_cost_per_request: float | None = Field(default=None, ge=0)
    max_p95_latency_s: float | None = Field(default=None, ge=0)
    max_failure_rate: float | None = Field(default=None, ge=0, le=1)


class ConfigurationCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    provider: ProviderName
    model: str = Field(min_length=1, max_length=120)
    max_tokens: int = Field(default=1024, ge=1, le=32000)
    temperature: float = Field(default=0.0, ge=0, le=2)
    effort: str | None = None
    prompt_version: str = Field(default="v1", max_length=50)
    system_prompt: str | None = None
    prompt_template: str = Field(min_length=1)
    output_format: OutputFormat = OutputFormat.TEXT
    output_schema: dict[str, Any] | None = None

    @field_validator("prompt_template")
    @classmethod
    def must_reference_input(cls, value: str) -> str:
        if "{input}" not in value:
            raise ValueError("prompt_template must contain the '{input}' placeholder")
        return value

    @field_validator("output_schema")
    @classmethod
    def valid_json_schema(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Reject a malformed schema now rather than on every run.

        Providers enforce it server-side, so a bad schema would otherwise fail
        the whole dataset one 400 at a time with a vendor-specific message.
        """
        if value is None:
            return value
        import jsonschema

        try:
            jsonschema.Draft202012Validator.check_schema(value)
        except jsonschema.SchemaError as exc:
            raise ValueError(f"output_schema is not a valid JSON Schema: {exc.message}") from exc
        return value

    @field_validator("effort")
    @classmethod
    def known_effort(cls, value: str | None) -> str | None:
        if value is not None and value not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {list(EFFORT_LEVELS)}")
        return value

    @model_validator(mode="after")
    def knobs_must_apply_to_provider(self) -> "ConfigurationCreate":
        # Reject unsupported knobs instead of dropping them: a silently ignored
        # temperature would make one configuration look identical to another
        # and quietly invalidate the comparison.
        if self.temperature and self.provider not in PROVIDERS_SUPPORTING_TEMPERATURE:
            raise ValueError(
                f"provider '{self.provider}' does not accept temperature "
                f"(the Anthropic API removed sampling parameters); use 'effort' instead"
            )
        if self.effort and self.provider not in PROVIDERS_SUPPORTING_EFFORT:
            raise ValueError(
                f"provider '{self.provider}' does not accept effort; use 'temperature' instead"
            )
        return self


class ConfigurationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    experiment_id: uuid.UUID
    name: str
    provider: ProviderName
    model: str
    max_tokens: int
    temperature: float
    effort: str | None
    prompt_version: str
    system_prompt: str | None
    prompt_template: str
    output_format: OutputFormat
    output_schema: dict[str, Any] | None
    locked: bool
    created_at: datetime


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    task_type: TaskType
    dataset_id: uuid.UUID
    constraints: ExperimentConstraints = Field(default_factory=ExperimentConstraints)
    priority: list[str] = Field(default_factory=lambda: list(VALID_PRIORITIES))
    judge_provider: ProviderName | None = None
    judge_model: str | None = None
    configurations: list[ConfigurationCreate] = Field(min_length=1)

    @field_validator("priority")
    @classmethod
    def valid_priority(cls, value: list[str]) -> list[str]:
        unknown = [p for p in value if p not in VALID_PRIORITIES]
        if unknown:
            raise ValueError(f"unknown priority axes: {unknown}; allowed: {list(VALID_PRIORITIES)}")
        return value

    @model_validator(mode="after")
    def output_format_suits_the_task(self) -> "ExperimentCreate":
        """Only extraction is scored against JSON.

        The other evaluators read the model's output as text — a label, prose,
        an answer with inline [n] citations. A JSON configuration there would be
        compared as raw syntax and score near zero however good the answer is,
        so it is rejected rather than accepted and quietly mis-scored.
        """
        if self.task_type is TaskType.EXTRACTION:
            return self
        offenders = [c.name for c in self.configurations if c.output_format is OutputFormat.JSON]
        if offenders:
            raise ValueError(
                f"task type '{self.task_type}' is scored on the model's text, so "
                f"output_format 'json' does not apply; offending configurations: {offenders}"
            )
        return self


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    task_type: TaskType
    dataset_id: uuid.UUID
    status: ExperimentStatus
    error: str | None
    constraints: dict[str, Any]
    priority: list[str]
    judge_provider: ProviderName | None
    judge_model: str | None
    created_at: datetime
    configurations: list[ConfigurationOut] = Field(default_factory=list)


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    configuration_id: uuid.UUID
    dataset_item_id: uuid.UUID
    status: RunStatus
    raw_output: str | None
    error: str | None
    retry_count: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost: float


class ConfigurationMetricsOut(BaseModel):
    configuration_id: str
    configuration_name: str
    total_cases: int
    successful_cases: int
    quality_score: float
    # Calls that did not complete (API error, timeout, unparseable output).
    failure_rate: float
    # Calls that completed but were flagged by an evaluator. Distinct from
    # failure_rate: a run can be 0% errors while most answers are wrong.
    flagged_rate: float = 0.0
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    avg_cost_per_request: float
    total_cost: float
    retry_count: int
    status_counts: dict[str, int]
    failure_categories: dict[str, int]
    # Which evaluator produced quality_score. A generation experiment scored by
    # a judge and one scored by lexical overlap are very different claims.
    primary_evaluator: str | None = None
    # Classification only: per-class precision/recall/F1 and confusion matrix.
    classification: dict[str, Any] | None = None


class RecommendationOut(BaseModel):
    configuration_id: uuid.UUID | None
    reason: str
    metrics_snapshot: dict[str, Any]
    created_at: datetime


class ExperimentResults(BaseModel):
    experiment_id: uuid.UUID
    status: ExperimentStatus
    metrics: list[ConfigurationMetricsOut]
    recommendation: RecommendationOut | None


class FailureOut(BaseModel):
    run_id: uuid.UUID
    configuration_id: uuid.UUID
    category: str
    detail: str | None
    input: str
    expected_output: Any
    actual_output: str | None
