import statistics
from collections import Counter
from dataclasses import dataclass, field

from app.core.enums import RunStatus
from app.models.run import ExperimentRun
from app.services.evaluations.deterministic import PRIMARY_EVALUATORS


@dataclass
class ConfigurationMetrics:
    configuration_id: str
    configuration_name: str
    total_cases: int
    successful_cases: int
    quality_score: float
    failure_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    avg_cost_per_request: float
    total_cost: float
    retry_count: int
    status_counts: dict[str, int] = field(default_factory=dict)
    failure_categories: dict[str, int] = field(default_factory=dict)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Avoids interpolation so p95 is always an observed value."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered) + 0.5) - 1))
    return ordered[index]


def aggregate_configuration(
    configuration_id: str, configuration_name: str, runs: list[ExperimentRun]
) -> ConfigurationMetrics:
    total = len(runs)
    successful = [r for r in runs if r.status == RunStatus.SUCCESS]
    latencies = [r.latency_ms for r in successful]

    # A failed run scores zero rather than being excluded — a config that
    # crashes on half the dataset is not a high-quality config.
    scores: list[float] = []
    for run in runs:
        # Select by name, not by position: a run carries several evaluations and
        # the database gives no ordering guarantee, so "the first non-judge one"
        # would be a coin flip once a second deterministic evaluator exists.
        primary = next((e for e in run.evaluations if e.evaluator_name in PRIMARY_EVALUATORS), None)
        if primary is None:
            # Nothing deterministic scored this run; fall back to whatever did.
            primary = run.evaluations[0] if run.evaluations else None
        scores.append(primary.score if primary else 0.0)

    failure_categories = Counter(f.category.value for r in runs for f in r.failures)

    return ConfigurationMetrics(
        configuration_id=configuration_id,
        configuration_name=configuration_name,
        total_cases=total,
        successful_cases=len(successful),
        quality_score=statistics.fmean(scores) if scores else 0.0,
        failure_rate=(total - len(successful)) / total if total else 0.0,
        avg_latency_ms=statistics.fmean(latencies) if latencies else 0.0,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        total_input_tokens=sum(r.input_tokens for r in runs),
        total_output_tokens=sum(r.output_tokens for r in runs),
        avg_cost_per_request=sum(r.estimated_cost for r in runs) / total if total else 0.0,
        total_cost=sum(r.estimated_cost for r in runs),
        retry_count=sum(r.retry_count for r in runs),
        status_counts=dict(Counter(r.status.value for r in runs)),
        failure_categories=dict(failure_categories),
    )
