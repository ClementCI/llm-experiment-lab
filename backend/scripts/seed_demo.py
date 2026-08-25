"""Seed the invoice benchmark and run it end to end.

Usage (with the API running and ANTHROPIC_API_KEY set):

    uv run python scripts/seed_demo.py

Creates the dataset, an experiment with two Anthropic configurations that
differ only by prompt version, triggers the run, and polls until results are
available. Judge selection is automatic and always picks a model other than the
one under test.
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx

API = "http://localhost:8000"
DATASET_PATH = Path(__file__).resolve().parents[2] / "datasets" / "invoice_dataset_v1.jsonl"

GENERATOR_MODEL = "claude-haiku-4-5"
# Must differ from the generator: a model grading its own output rewards its own
# idiosyncrasies, and the judge refuses that pairing outright.
JUDGE_MODEL = "claude-sonnet-4-6"

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "total": {"type": "number"},
        "currency": {"type": "string"},
    },
    "required": ["invoice_number", "total", "currency"],
    "additionalProperties": False,
}

PROMPT_V1 = "Extract the invoice details from the following document:\n\n{input}"

PROMPT_V2 = """Extract the invoice details from the document below.

Rules:
- `total` is the final amount actually payable, after any discount or credit note.
- `currency` is the currency attached to that final total, not the first currency mentioned.
- Return numbers as plain decimals with no thousands separators or currency symbols.

Document:
{input}"""


def load_items() -> list[dict]:
    items = []
    for line in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


async def main() -> int:
    items = load_items()
    calls = len(items) * 2
    print(f"Loaded {len(items)} dataset items from {DATASET_PATH.name}")
    print(
        f"This makes real API calls: {calls} generation ({GENERATOR_MODEL}) "
        f"+ {calls} judge ({JUDGE_MODEL}). Expect roughly $0.10-0.20."
    )

    async with httpx.AsyncClient(base_url=API, timeout=60) as client:
        dataset = await client.post(
            "/datasets",
            json={
                "name": "invoice_dataset",
                "version": "v1",
                "description": "Structured invoice extraction benchmark",
                "items": items,
            },
        )
        dataset.raise_for_status()
        dataset_id = dataset.json()["id"]
        print(f"Created dataset {dataset_id}")

        def config(name: str, model: str, template: str, version: str) -> dict:
            return {
                "name": name,
                "provider": "anthropic",
                "model": model,
                "max_tokens": 512,
                "prompt_version": version,
                "system_prompt": "You extract structured data from invoices.",
                "prompt_template": template,
                "output_format": "json",
                "output_schema": EXTRACTION_SCHEMA,
            }

        experiment = await client.post(
            "/experiments",
            json={
                "name": "Invoice Extraction Benchmark",
                "description": "Compare prompt versions on structured invoice extraction.",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "constraints": {
                    "min_quality": 0.95,
                    "max_cost_per_request": 0.03,
                    "max_p95_latency_s": 5.0,
                },
                "priority": ["quality", "cost", "latency"],
                # Pinned explicitly: automatic selection would pick Haiku, which
                # is also the generator here, and the judge refuses to grade the
                # model under test. A different model keeps the scores honest.
                "judge_provider": "anthropic",
                "judge_model": JUDGE_MODEL,
                "configurations": [
                    config("haiku + prompt v1", GENERATOR_MODEL, PROMPT_V1, "v1"),
                    config("haiku + prompt v2", GENERATOR_MODEL, PROMPT_V2, "v2"),
                ],
            },
        )
        experiment.raise_for_status()
        experiment_id = experiment.json()["id"]
        print(f"Created experiment {experiment_id}")

        run = await client.post(f"/experiments/{experiment_id}/run")
        run.raise_for_status()
        print("Run started, polling for results...")

        for _ in range(120):
            await asyncio.sleep(2)
            results = await client.get(f"/experiments/{experiment_id}/results")
            results.raise_for_status()
            body = results.json()
            if body["status"] in ("completed", "failed"):
                break
        else:
            print("Timed out waiting for the experiment to finish")
            return 1

        if body["status"] == "failed":
            detail = await client.get(f"/experiments/{experiment_id}")
            print(f"Experiment failed: {detail.json().get('error')}")
            return 1

        print(f"\n{'Configuration':<24} {'Quality':>8} {'Cost/req':>10} {'p95':>8} {'Fails':>6}")
        print("-" * 60)
        for m in body["metrics"]:
            print(
                f"{m['configuration_name']:<24} "
                f"{m['quality_score']:>7.1%} "
                f"{m['avg_cost_per_request']:>10.5f} "
                f"{m['p95_latency_ms'] / 1000:>7.2f}s "
                f"{m['failure_rate']:>5.0%}"
            )

        recommendation = body["recommendation"]
        print(f"\nRecommendation: {recommendation['reason']}")
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
