"""Populate the database with a finished experiment for UI development.

Writes runs, evaluations, failures and a recommendation directly, so the
frontend can be exercised without provider API keys or a live run. The numbers
are synthetic but shaped like real output: one configuration beats the quality
bar, one misses it, and the failures span several categories.

    DATABASE_URL=sqlite+aiosqlite:///./dev.db uv run python scripts/seed_dev_data.py

This is development tooling, not part of the product.
"""

import asyncio
import json
import random
import sys
import uuid
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.core.enums import (
    EvaluatorType,
    ExperimentStatus,
    FailureCategory,
    OutputFormat,
    ProviderName,
    RunStatus,
    TaskType,
)
from app.models.dataset import Dataset, DatasetItem
from app.models.experiment import Configuration, Experiment
from app.models.run import Evaluation, ExperimentRun, Failure, Recommendation
from app.services.experiments.metrics import aggregate_configuration
from app.services.experiments.recommendation import recommend
from app.services.providers.pricing import estimate_cost

DATASET_PATH = Path(__file__).resolve().parents[2] / "datasets" / "invoice_dataset_v1.jsonl"

SYSTEM_PROMPT = "You extract structured data from invoices."

PROMPT_V1 = "Extract the invoice details from the following document:\n\n{input}"

PROMPT_V2 = """Extract the invoice details from the document below.

Rules:
- `total` is the final amount actually payable, after any discount or credit note.
- `currency` is the currency attached to that final total, not the first currency mentioned.
- Return numbers as plain decimals with no thousands separators.

Document:
{input}"""


def load_items() -> list[dict]:
    return [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def synth_output(expected: dict, mode: str) -> tuple[str, list[tuple[FailureCategory, str]]]:
    """Produce a plausible model output for a given failure mode."""
    if mode == "correct":
        return json.dumps(expected), []
    if mode == "wrong_currency":
        wrong = {**expected, "currency": "USD" if expected["currency"] != "USD" else "EUR"}
        return json.dumps(wrong), [
            (
                FailureCategory.WRONG_VALUE,
                f"field 'currency': expected {expected['currency']!r}, got {wrong['currency']!r}",
            )
        ]
    if mode == "missing_field":
        partial = {k: v for k, v in expected.items() if k != "currency"}
        return json.dumps(partial), [(FailureCategory.MISSING_FIELD, "missing field 'currency'")]
    if mode == "wrong_total":
        wrong = {**expected, "total": round(expected["total"] * 1.2, 2)}
        return json.dumps(wrong), [
            (
                FailureCategory.WRONG_VALUE,
                f"field 'total': expected {expected['total']!r}, got {wrong['total']!r}",
            )
        ]
    # invalid_json
    return (
        f"The invoice number is {expected['invoice_number']} and the total is "
        f"{expected['total']} {expected['currency']}.",
        [(FailureCategory.INVALID_JSON, "output was not parseable as JSON")],
    )


# Baseline stumbles on the harder cases; the tightened prompt fixes most of them.
BASELINE_MODES = [
    "correct",
    "correct",
    "wrong_currency",
    "correct",
    "wrong_total",
    "wrong_currency",
    "correct",
    "missing_field",
    "correct",
    "correct",
    "correct",
    "wrong_total",
    "correct",
    "correct",
    "correct",
    "invalid_json",
    "correct",
    "missing_field",
]
TIGHTENED_MODES = [
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "correct",
    "wrong_total",
    "correct",
    "correct",
]


async def main() -> int:
    settings = get_settings()
    if "sqlite" not in settings.database_url and "localhost" not in settings.database_url:
        print(f"Refusing to seed a non-local database: {settings.database_url}", file=sys.stderr)
        return 1

    random.seed(7)  # stable latencies across reseeds
    items_data = load_items()
    engine = create_async_engine(settings.database_url)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)

    async with sessionmaker() as session:
        dataset = Dataset(
            name="invoice_dataset",
            version="v1",
            description="Structured invoice extraction benchmark",
        )
        dataset.items = [
            DatasetItem(
                input=record["input"],
                expected_output=record["expected_output"],
                item_metadata=record.get("metadata", {}),
            )
            for record in items_data
        ]
        session.add(dataset)
        await session.flush()

        experiment = Experiment(
            name="Invoice Extraction Benchmark",
            description="Does a tightened prompt fix the multi-currency failures?",
            task_type=TaskType.EXTRACTION,
            dataset_id=dataset.id,
            status=ExperimentStatus.COMPLETED,
            constraints={
                "min_quality": 0.95,
                "max_cost_per_request": 0.03,
                "max_p95_latency_s": 5.0,
            },
            priority=["quality", "cost", "latency"],
            judge_provider=ProviderName.ANTHROPIC,
            judge_model="claude-haiku-4-5",
        )

        def make_config(name: str, template: str, version: str) -> Configuration:
            return Configuration(
                name=name,
                provider=ProviderName.ANTHROPIC,
                model="claude-haiku-4-5",
                max_tokens=512,
                prompt_version=version,
                system_prompt=SYSTEM_PROMPT,
                prompt_template=template,
                output_format=OutputFormat.JSON,
                locked=True,
            )

        baseline = make_config("haiku + prompt v1", PROMPT_V1, "v1")
        tightened = make_config("haiku + prompt v2", PROMPT_V2, "v2")
        experiment.configurations = [baseline, tightened]
        session.add(experiment)
        await session.flush()

        all_runs: dict[str, list[ExperimentRun]] = {}
        for config, modes, latency_base in (
            (baseline, BASELINE_MODES, 900),
            (tightened, TIGHTENED_MODES, 1150),  # longer prompt, slightly slower
        ):
            runs: list[ExperimentRun] = []
            for item, record, mode in zip(dataset.items, items_data, modes, strict=True):
                expected = record["expected_output"]
                content, failures = synth_output(expected, mode)

                input_tokens = 180 + len(record["input"]) // 4
                output_tokens = 40
                latency = latency_base + random.uniform(-200, 450)

                run = ExperimentRun(
                    experiment_id=experiment.id,
                    configuration_id=config.id,
                    dataset_item_id=item.id,
                    raw_output=content,
                    status=(
                        RunStatus.INVALID_OUTPUT if mode == "invalid_json" else RunStatus.SUCCESS
                    ),
                    latency_ms=latency,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost=estimate_cost(
                        ProviderName.ANTHROPIC, config.model, input_tokens, output_tokens
                    ),
                    finish_reason="end_turn",
                )

                matched = (
                    sum(
                        1
                        for key, value in expected.items()
                        if json.loads(content).get(key) == value
                    )
                    if mode != "invalid_json"
                    else 0
                )
                score = matched / len(expected) if mode != "invalid_json" else 0.0

                # Assign both collections outright: leaving one untouched makes
                # it unloaded after flush, and aggregating would then trigger a
                # lazy load from sync context.
                run.evaluations = [
                    Evaluation(
                        evaluator_type=EvaluatorType.DETERMINISTIC,
                        evaluator_name="field_accuracy",
                        evaluator_version="v1",
                        score=score,
                        criteria={"valid_json": mode != "invalid_json"},
                    ),
                    Evaluation(
                        evaluator_type=EvaluatorType.LLM_JUDGE,
                        evaluator_name="llm_judge",
                        evaluator_model="claude-haiku-4-5",
                        score=min(1.0, score + 0.05),
                        criteria={
                            "correctness": score,
                            "relevance": 0.95,
                            "completeness": score,
                        },
                        reason=(
                            "Matches the reference extraction."
                            if score == 1.0
                            else "Extracted values diverge from the reference."
                        ),
                    ),
                ]
                run.failures = [
                    Failure(category=category, detail=detail) for category, detail in failures
                ]

                runs.append(run)

            session.add_all(runs)
            all_runs[str(config.id)] = runs

        await session.flush()

        metrics = [
            aggregate_configuration(str(config.id), config.name, all_runs[str(config.id)])
            for config in (baseline, tightened)
        ]
        result = recommend(metrics, experiment.constraints, experiment.priority)

        session.add(
            Recommendation(
                experiment_id=experiment.id,
                configuration_id=(
                    uuid.UUID(result.configuration_id) if result.configuration_id else None
                ),
                reason=result.reason,
                metrics_snapshot={
                    "configurations": [m.__dict__ for m in metrics],
                    "ranking": result.ranked_configuration_ids,
                    "constraint_checks": [c.__dict__ for c in result.constraint_checks],
                },
            )
        )
        await session.commit()

    await engine.dispose()

    print(f"Seeded experiment {experiment.id}")
    for m in metrics:
        print(
            f"  {m.configuration_name:<22} quality={m.quality_score:.1%} "
            f"cost=${m.avg_cost_per_request:.5f} p95={m.p95_latency_ms / 1000:.2f}s"
        )
    print(f"\n{result.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
