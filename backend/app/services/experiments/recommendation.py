"""Deterministic configuration selection.

The winner is chosen entirely by measured numbers. An LLM may later narrate the
result, but it never influences which configuration is picked.
"""

from dataclasses import dataclass
from typing import Any

from app.services.experiments.metrics import ConfigurationMetrics

VALID_PRIORITIES = ("quality", "cost", "latency")


@dataclass
class ConstraintCheck:
    configuration_id: str
    satisfied: bool
    violations: list[str]


@dataclass
class RecommendationResult:
    configuration_id: str | None
    reason: str
    constraint_checks: list[ConstraintCheck]
    ranked_configuration_ids: list[str]


def check_constraints(
    metrics: ConfigurationMetrics, constraints: dict[str, Any]
) -> ConstraintCheck:
    violations: list[str] = []

    min_quality = constraints.get("min_quality")
    if min_quality is not None and metrics.quality_score < min_quality:
        violations.append(
            f"quality {metrics.quality_score:.3f} < required {float(min_quality):.3f}"
        )

    max_cost = constraints.get("max_cost_per_request")
    if max_cost is not None and metrics.avg_cost_per_request > max_cost:
        violations.append(
            f"cost/request ${metrics.avg_cost_per_request:.5f} > allowed ${float(max_cost):.5f}"
        )

    max_latency = constraints.get("max_p95_latency_s")
    if max_latency is not None and metrics.p95_latency_ms / 1000 > max_latency:
        violations.append(
            f"p95 latency {metrics.p95_latency_ms / 1000:.2f}s > allowed {float(max_latency):.2f}s"
        )

    max_failure_rate = constraints.get("max_failure_rate")
    if max_failure_rate is not None and metrics.failure_rate > max_failure_rate:
        violations.append(
            f"failure rate {metrics.failure_rate:.3f} > allowed {float(max_failure_rate):.3f}"
        )

    return ConstraintCheck(
        configuration_id=metrics.configuration_id,
        satisfied=not violations,
        violations=violations,
    )


def _usd(value: float) -> str:
    """Per-request costs sit far below a cent; fixed decimals hide differences."""
    if value == 0:
        return "$0"
    if value < 0.01:
        return f"${value:.8f}".rstrip("0")
    return f"${value:.4f}"


def _axis_value(axis: str, metrics: ConfigurationMetrics) -> float:
    return {
        "quality": metrics.quality_score,
        "cost": metrics.avg_cost_per_request,
        "latency": metrics.p95_latency_ms,
    }[axis]


def _axis_display(axis: str, metrics: ConfigurationMetrics) -> str:
    if axis == "quality":
        return f"{metrics.quality_score:.1%}"
    if axis == "cost":
        return f"{_usd(metrics.avg_cost_per_request)}/request"
    return f"{metrics.p95_latency_ms / 1000:.2f}s"


def _decisive_axis(
    best: ConfigurationMetrics, runner_up: ConfigurationMetrics, priority: list[str]
) -> str | None:
    """The first priority axis on which the winner actually differs.

    Without this the explanation cannot say why one configuration beat another
    when they tie on the headline metric — which is the common case once two
    configurations both hit their quality target.
    """
    for axis in priority:
        if _axis_value(axis, best) != _axis_value(axis, runner_up):
            return axis
    return None


def _sort_key(metrics: ConfigurationMetrics, priority: list[str]) -> tuple[float, ...]:
    axes = {
        "quality": -metrics.quality_score,  # higher is better
        "cost": metrics.avg_cost_per_request,
        "latency": metrics.p95_latency_ms,
    }
    ordered = [axes[p] for p in priority if p in axes]
    # Break ties on the remaining axes so ranking is fully deterministic.
    ordered.extend(axes[p] for p in VALID_PRIORITIES if p not in priority)
    return tuple(ordered)


def recommend(
    all_metrics: list[ConfigurationMetrics],
    constraints: dict[str, Any],
    priority: list[str] | None = None,
) -> RecommendationResult:
    priority = [p for p in (priority or list(VALID_PRIORITIES)) if p in VALID_PRIORITIES]
    if not priority:
        priority = list(VALID_PRIORITIES)

    checks = [check_constraints(m, constraints) for m in all_metrics]
    satisfied_ids = {c.configuration_id for c in checks if c.satisfied}
    valid = [m for m in all_metrics if m.configuration_id in satisfied_ids]

    if not valid:
        # Nothing qualifies. Still rank everything so the user sees the near misses.
        ranked_all = sorted(all_metrics, key=lambda m: _sort_key(m, priority))
        names = {m.configuration_id: m.configuration_name for m in all_metrics}
        return RecommendationResult(
            configuration_id=None,
            reason=(
                "No configuration satisfied all constraints. "
                + "; ".join(
                    f"{names[c.configuration_id]}: " + ", ".join(c.violations)
                    for c in checks
                    if c.violations
                )
            )[:8000],
            constraint_checks=checks,
            ranked_configuration_ids=[m.configuration_id for m in ranked_all],
        )

    ranked = sorted(valid, key=lambda m: _sort_key(m, priority))
    best = ranked[0]

    parts = [
        f"'{best.configuration_name}' wins, ranked by {' > '.join(priority)}.",
        (
            f"Quality {best.quality_score:.1%}, cost {_usd(best.avg_cost_per_request)}/request, "
            f"p95 latency {best.p95_latency_ms / 1000:.2f}s, "
            f"failure rate {best.failure_rate:.1%}."
        ),
    ]

    if len(ranked) > 1:
        runner_up = ranked[1]
        axis = _decisive_axis(best, runner_up, priority)
        if axis is None:
            parts.append(
                f"It is tied with '{runner_up.configuration_name}' on every ranked axis; "
                "the order is a deterministic tie-break, not a measured difference."
            )
        else:
            tied = [
                a
                for a in priority
                if a == axis or _axis_value(a, best) == _axis_value(a, runner_up)
            ]
            tied_before = [a for a in tied if a != axis]
            detail = (
                f"Decided on {axis}: {_axis_display(axis, best)} versus "
                f"{_axis_display(axis, runner_up)} for '{runner_up.configuration_name}'."
            )
            if tied_before:
                detail += f" They tie on {' and '.join(tied_before)}."
            lower = [a for a in priority[priority.index(axis) + 1 :]]
            if lower:
                detail += (
                    f" {' and '.join(lower).capitalize()} did not affect the outcome, "
                    f"being ranked below {axis}."
                )
            parts.append(detail)

    parts.append(f"{len(valid)} of {len(all_metrics)} configurations satisfied the constraints.")
    reason = " ".join(parts)
    return RecommendationResult(
        configuration_id=best.configuration_id,
        reason=reason,
        constraint_checks=checks,
        ranked_configuration_ids=[m.configuration_id for m in ranked],
    )
