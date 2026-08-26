import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.enums import FailureCategory

EVALUATOR_VERSION = "v1"

# Evaluators eligible to be an experiment's headline score. Everything else —
# schema validity, the LLM judge — is diagnostic. Naming them explicitly means
# adding a secondary evaluator cannot silently promote itself to the primary
# metric just because evaluation rows loaded in a different order.
PRIMARY_EVALUATORS = frozenset({"exact_match", "field_accuracy"})


@dataclass
class EvalResult:
    score: float
    criteria: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    failures: list[tuple[FailureCategory, str]] = field(default_factory=list)


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_json_output(raw: str) -> Any | None:
    """Best-effort JSON extraction from a model response.

    Models often wrap JSON in fences or prose even under json mode, so try the
    raw string, then a fenced block, then the outermost brace span.
    """
    for candidate in _json_candidates(raw):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _json_candidates(raw: str) -> list[str]:
    if not raw:
        return []
    candidates = [raw.strip()]
    fenced = _JSON_BLOCK.search(raw)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    return candidates


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return round(float(value), 6)
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def exact_match(raw_output: str, expected: Any) -> EvalResult:
    actual = _normalize(raw_output)
    target = _normalize(expected if isinstance(expected, str) else json.dumps(expected))
    if actual == target:
        return EvalResult(score=1.0, criteria={"match": True})
    return EvalResult(
        score=0.0,
        criteria={"match": False, "expected": expected, "actual": raw_output},
        failures=[(FailureCategory.WRONG_LABEL, f"expected {expected!r}, got {raw_output!r}")],
    )


def field_accuracy(raw_output: str, expected: Any) -> EvalResult:
    """Score a structured extraction by the fraction of expected fields matched."""
    parsed = parse_json_output(raw_output)
    if parsed is None:
        return EvalResult(
            score=0.0,
            criteria={"valid_json": False},
            failures=[(FailureCategory.INVALID_JSON, "output was not parseable as JSON")],
        )
    if not isinstance(expected, dict):
        return exact_match(json.dumps(parsed), expected)
    if not isinstance(parsed, dict):
        return EvalResult(
            score=0.0,
            criteria={"valid_json": True, "shape": "expected object"},
            failures=[(FailureCategory.INVALID_JSON, "expected a JSON object")],
        )

    per_field: dict[str, bool] = {}
    failures: list[tuple[FailureCategory, str]] = []
    for key, expected_value in expected.items():
        if key not in parsed:
            per_field[key] = False
            failures.append((FailureCategory.MISSING_FIELD, f"missing field '{key}'"))
            continue
        matched = _normalize(parsed[key]) == _normalize(expected_value)
        per_field[key] = matched
        if not matched:
            failures.append(
                (
                    FailureCategory.WRONG_VALUE,
                    f"field '{key}': expected {expected_value!r}, got {parsed[key]!r}",
                )
            )

    score = sum(per_field.values()) / len(per_field) if per_field else 1.0
    return EvalResult(
        score=score,
        criteria={"valid_json": True, "fields": per_field},
        failures=failures,
    )


def schema_validity(raw_output: str, schema: dict[str, Any] | None) -> EvalResult:
    parsed = parse_json_output(raw_output)
    if parsed is None:
        return EvalResult(
            score=0.0,
            criteria={"valid_json": False},
            failures=[(FailureCategory.INVALID_JSON, "output was not parseable as JSON")],
        )
    if schema is None:
        return EvalResult(score=1.0, criteria={"valid_json": True})

    import jsonschema

    try:
        jsonschema.validate(parsed, schema)
    except jsonschema.ValidationError as exc:
        return EvalResult(
            score=0.0,
            criteria={"valid_json": True, "schema_valid": False},
            failures=[(FailureCategory.INVALID_JSON, f"schema violation: {exc.message}")],
        )
    return EvalResult(score=1.0, criteria={"valid_json": True, "schema_valid": True})
