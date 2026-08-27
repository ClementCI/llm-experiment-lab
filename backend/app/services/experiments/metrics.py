import statistics
from collections import Counter
from dataclasses import dataclass, field

from app.core.enums import RunStatus
from app.models.run import Evaluation, ExperimentRun
from app.services.evaluations.classification import build_report
from app.services.evaluations.deterministic import (
    PRIMARY_EVALUATOR_PREFERENCE,
    PRIMARY_EVALUATORS,
)


@dataclass
class ConfigurationMetrics:
    configuration_id: str
    configuration_name: str
    total_cases: int
    successful_cases: int
    quality_score: float
    # Fraction of cases whose *call* did not complete: API error, timeout, rate
    # limit, unparseable output. This is what `max_failure_rate` constrains.
    failure_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    avg_cost_per_request: float
    total_cost: float
    retry_count: int
    # Fraction of cases that completed but were flagged by an evaluator —
    # hallucination, wrong label, missing citation, low judge score. A run can
    # be a perfect 0% on failure_rate while most answers are wrong, so
    # collapsing the two into one number would be actively misleading.
    flagged_rate: float = 0.0
    status_counts: dict[str, int] = field(default_factory=dict)
    failure_categories: dict[str, int] = field(default_factory=dict)
    # Which evaluator produced quality_score. Without it a reader cannot tell
    # whether a generation experiment was scored by a judge or by lexical
    # overlap, which are very different claims.
    primary_evaluator: str | None = None
    # Populated only for classification, where per-class precision/recall/F1 and
    # the confusion matrix need every prediction at once.
    classification: dict | None = None


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Avoids interpolation so p95 is always an observed value."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered) + 0.5) - 1))
    return ordered[index]


def _pick_primary(run: ExperimentRun, preference: tuple[str, ...]) -> Evaluation | None:
    """Highest-preference evaluation present on this run.

    Selected by name rather than position: a run carries several evaluations and
    the database guarantees no ordering, so anything positional would be a coin
    flip.
    """
    by_name = {e.evaluator_name: e for e in run.evaluations}
    for name in preference:
        if name in by_name:
            return by_name[name]
    # Unknown task type, or the preferred evaluators did not run.
    for evaluation in run.evaluations:
        if evaluation.evaluator_name in PRIMARY_EVALUATORS:
            return evaluation
    return run.evaluations[0] if run.evaluations else None


def _primary_score(run: ExperimentRun, preference: tuple[str, ...]) -> float:
    primary = _pick_primary(run, preference)
    return primary.score if primary else 0.0


def _classification_report(runs: list[ExperimentRun]) -> dict | None:
    """Corpus-level per-class metrics, from labels each run recorded."""
    pairs: list[tuple[str, str]] = []
    for run in runs:
        for evaluation in run.evaluations:
            if evaluation.evaluator_name != "classification_accuracy":
                continue
            criteria = evaluation.criteria or {}
            expected, predicted = criteria.get("expected_label"), criteria.get("predicted_label")
            if isinstance(expected, str) and isinstance(predicted, str):
                pairs.append((expected, predicted))
    return build_report(pairs).as_dict() if pairs else None


def aggregate_configuration(
    configuration_id: str,
    configuration_name: str,
    runs: list[ExperimentRun],
    task_type: str | None = None,
) -> ConfigurationMetrics:
    total = len(runs)
    successful = [r for r in runs if r.status == RunStatus.SUCCESS]
    latencies = [r.latency_ms for r in successful]

    preference = PRIMARY_EVALUATOR_PREFERENCE.get(str(task_type) if task_type else "", ())

    # A failed run scores zero rather than being excluded — a config that
    # crashes on half the dataset is not a high-quality config.
    scores = [_primary_score(run, preference) for run in runs]
    chosen = next((_pick_primary(r, preference) for r in runs if r.evaluations), None)

    failure_categories = Counter(f.category.value for r in runs for f in r.failures)
    classification = _classification_report(runs)
    # Per case, not per failure: one answer with a hallucination and a bad
    # citation is one bad answer, not two.
    flagged = sum(1 for r in runs if r.failures)

    return ConfigurationMetrics(
        configuration_id=configuration_id,
        configuration_name=configuration_name,
        total_cases=total,
        successful_cases=len(successful),
        quality_score=statistics.fmean(scores) if scores else 0.0,
        failure_rate=(total - len(successful)) / total if total else 0.0,
        flagged_rate=flagged / total if total else 0.0,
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
        primary_evaluator=chosen.evaluator_name if chosen else None,
        classification=classification,
    )
