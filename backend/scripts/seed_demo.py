"""Seed a benchmark and run it end to end against live providers.

Usage (with the API running and at least one provider key configured):

    uv run python scripts/seed_demo.py

Creates the dataset, an experiment with two configurations that differ only by
prompt version, triggers the run, and polls until results are available.

One benchmark ships per task type; pick with DEMO_TASK:

    DEMO_TASK=extraction          invoices        -> field accuracy, schema validity
    DEMO_TASK=classification      support intents -> per-class P/R/F1, confusion matrix
    DEMO_TASK=generation          product copy    -> ROUGE/BLEU, judged
    DEMO_TASK=question_answering  policy Q&A      -> groundedness, citations, judged

The provider is chosen from whichever key is present, so the same demo works on
an Anthropic-only, OpenAI-only, or fully configured setup. Override with
DEMO_PROVIDER / DEMO_GENERATOR_MODEL / DEMO_JUDGE_MODEL.
"""

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.core.config import get_settings

API = os.getenv("DEMO_API_URL", "http://localhost:8000")
DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets"

# Generator is the cheap workhorse; the judge is a stronger, *different* model.
# They must differ: a model grading its own output rewards its own
# idiosyncrasies, and the judge refuses that pairing outright.
PROVIDER_DEFAULTS = {
    "anthropic": {"generator": "claude-haiku-4-5", "judge": "claude-sonnet-4-6"},
    "openai": {"generator": "gpt-4o-mini", "judge": "gpt-4o"},
    # Two naming variants of the same offline extractor. They score identically,
    # which is the honest result: the mock ignores the prompt, so a prompt
    # comparison cannot separate them. Useful precisely because it shows the
    # pipeline reporting a real null result rather than inventing a winner.
    "mock": {"generator": "rule-based-v1", "judge": "rule-based-v2"},
}


def resolve_provider() -> tuple[str, str, str]:
    """Pick provider and models from configured keys, allowing env overrides.

    Falls back to the offline mock provider when no key is configured, so the
    demo runs the real pipeline end to end on a fresh clone. Only the model
    responses are stubbed; every score, metric and recommendation is computed.
    """
    settings = get_settings()
    # OpenAI first: it is the default provider elsewhere, so with both keys
    # configured the demo matches what the UI would have created.
    available = [
        name
        for name, key in (
            ("openai", settings.openai_api_key),
            ("anthropic", settings.anthropic_api_key),
        )
        if key
    ] or ["mock"]

    provider = os.getenv("DEMO_PROVIDER") or available[0]
    if provider not in PROVIDER_DEFAULTS:
        raise SystemExit(f"Unknown DEMO_PROVIDER {provider!r}")
    if provider not in available and provider != "mock":
        raise SystemExit(f"DEMO_PROVIDER is {provider!r} but no key is configured for it.")

    defaults = PROVIDER_DEFAULTS[provider]
    generator = os.getenv("DEMO_GENERATOR_MODEL") or defaults["generator"]
    judge = os.getenv("DEMO_JUDGE_MODEL") or defaults["judge"]
    if judge == generator:
        raise SystemExit(
            f"Judge model must differ from the generator (both {generator!r}); "
            "the evaluator would otherwise be grading itself."
        )
    return provider, generator, judge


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

# Only extraction constrains its output. Classification, generation and question
# answering all produce plain text: a label, prose, and an answer with inline
# [n] citations respectively. Wrapping those in JSON would add a parsing layer
# between the model and the metric without changing what is being measured.


@dataclass(frozen=True)
class TaskDemo:
    """One runnable benchmark: dataset, two prompt variants, constraints.

    Every task ships two prompts that differ only in how much guidance they
    give, so each run is a like-for-like prompt comparison rather than an
    arbitrary pair of configurations.
    """

    dataset: str
    task_type: str
    description: str
    prompt_v1: str
    prompt_v2: str
    output_format: str = "text"
    output_schema: dict | None = None
    constraints: dict | None = None

    def constraint_set(self) -> dict:
        # Latency and cost ceilings are generous by default; quality is the axis
        # these demos are actually about.
        return self.constraints or {
            "min_quality": 0.95,
            "max_cost_per_request": 0.03,
            "max_p95_latency_s": 10.0,
        }


TASKS: dict[str, TaskDemo] = {
    "extraction": TaskDemo(
        dataset="extraction_invoices_v1.jsonl",
        task_type="extraction",
        description="Extract structured fields from invoices.",
        output_format="json",
        output_schema=EXTRACTION_SCHEMA,
        prompt_v1="Extract the invoice details from the following document:\n\n{input}",
        prompt_v2=(
            "Extract the invoice details from the document below.\n\n"
            "Rules:\n"
            "- `total` is the final amount actually payable, after any discount or "
            "credit note.\n"
            "- `currency` is the currency attached to that final total, not the first "
            "currency mentioned.\n"
            "- Return numbers as plain decimals with no thousands separators or "
            "currency symbols.\n\n"
            "Document:\n{input}"
        ),
    ),
    "classification": TaskDemo(
        dataset="classification_support_intent_v1.jsonl",
        task_type="classification",
        description="Route customer support messages to a single intent.",
        prompt_v1=(
            "Classify this customer message as one of: CANCELLATION, BILLING, "
            "TECHNICAL, SHIPPING, PRAISE.\n\nMessage:\n{input}"
        ),
        prompt_v2=(
            "Classify this customer message into exactly one intent.\n\n"
            "Labels:\n"
            "- CANCELLATION: wants to stop, pause or close the account\n"
            "- BILLING: disputes a charge, invoice or amount\n"
            "- TECHNICAL: something is broken or does not work\n"
            "- SHIPPING: a physical delivery problem\n"
            "- PRAISE: positive feedback with no request\n\n"
            "Rules:\n"
            "- Choose the customer's primary goal, not every topic they mention.\n"
            "- A complaint that ends in praise is PRAISE only if nothing is being "
            "asked for.\n"
            "- Reply with the label alone and nothing else.\n\n"
            "Message:\n{input}"
        ),
        # Intent routing on ambiguous messages: 95% would be an unrealistic bar.
        constraints={"min_quality": 0.80, "max_cost_per_request": 0.03},
    ),
    "generation": TaskDemo(
        dataset="generation_product_copy_v1.jsonl",
        task_type="generation",
        description="Write product copy from a specification.",
        prompt_v1="Write a short product description.\n\n{input}",
        prompt_v2=(
            "Write a short product description of two sentences.\n\n"
            "Rules:\n"
            "- Lead with what the product does for the buyer, not the brand name.\n"
            "- Use the given specifications; invent nothing.\n"
            "- Plain declarative sentences. No marketing superlatives.\n\n"
            "{input}"
        ),
        # Judged, and a judge rarely awards 95% on open-ended copy.
        constraints={"min_quality": 0.75, "max_cost_per_request": 0.03},
    ),
    "question_answering": TaskDemo(
        dataset="question_answering_policy_v1.jsonl",
        task_type="question_answering",
        description="Answer policy questions from a supplied context, with citations.",
        prompt_v1="Answer the question using the context.\n\n{input}",
        prompt_v2=(
            "Answer the question using only the numbered context passages.\n\n"
            "Rules:\n"
            # The bracket form is load-bearing: citations are matched on the
            # [n] marker, so any other phrasing scores as an uncited answer.
            "- Cite every passage you used by its number in square brackets, "
            "written exactly as [1] or [2]. Only that form counts; wording "
            "such as 'passage 1' does not.\n"
            "- Put the citations inside the answer sentence itself, not on a "
            "separate line or in a list.\n"
            "- If the context does not contain the answer, say so rather than "
            "guessing, and cite nothing.\n"
            "- Reply with the answer text only. No JSON, no preamble.\n"
            "- Answer in one or two sentences.\n\n"
            "{input}"
        ),
        constraints={"min_quality": 0.75, "max_cost_per_request": 0.03},
    ),
}


def resolve_task(name: str | None = None) -> TaskDemo:
    """Task chosen by the caller, else DEMO_TASK, else extraction.

    The per-task wrapper scripts pass a name directly; running this module
    without one falls back to the environment.
    """
    chosen = name or os.getenv("DEMO_TASK", "extraction")
    if chosen not in TASKS:
        raise SystemExit(f"Unknown task {chosen!r}. Choose from: {', '.join(TASKS)}")
    return TASKS[chosen]


def load_items(dataset: str) -> list[dict]:
    path = DATASET_ROOT / dataset
    if not path.exists():
        raise SystemExit(f"Dataset not found: {path}")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


async def main(task_name: str | None = None) -> int:
    task = resolve_task(task_name)
    provider, generator_model, judge_model = resolve_provider()
    items = load_items(task.dataset)
    calls = len(items) * 2
    print(f"Task: {task.task_type} — {task.description}")
    print(f"Loaded {len(items)} dataset items from {task.dataset}")
    print(f"Provider: {provider} | generator: {generator_model} | judge: {judge_model}")
    if provider == "mock":
        print(
            "No provider key configured, so this runs offline against the "
            "deterministic mock. The full pipeline still executes: only the model "
            "responses are stubbed, every score and metric is measured."
        )
    else:
        print(f"This makes {calls} generation + {calls} judge real API calls.")

    async with httpx.AsyncClient(base_url=API, timeout=60) as client:
        dataset = await client.post(
            "/datasets",
            json={
                "name": task.dataset.removesuffix(".jsonl"),
                "version": "v1",
                "description": task.description,
                "items": items,
            },
        )
        dataset.raise_for_status()
        dataset_id = dataset.json()["id"]
        print(f"Created dataset {dataset_id}")

        def config(name: str, model: str, template: str, version: str) -> dict:
            return {
                "name": name,
                "provider": provider,
                "model": model,
                "max_tokens": 512,
                "prompt_version": version,
                "prompt_template": template,
                "output_format": task.output_format,
                "output_schema": task.output_schema,
            }

        experiment = await client.post(
            "/experiments",
            json={
                "name": f"{task.task_type.replace('_', ' ').title()} ({generator_model})",
                "description": f"Compare prompt versions. {task.description}",
                "task_type": task.task_type,
                "dataset_id": dataset_id,
                "constraints": task.constraint_set(),
                "priority": ["quality", "cost", "latency"],
                # Pinned explicitly: automatic selection would pick the same
                # cheap model used as the generator, and the judge refuses to
                # grade the model under test. A different model keeps the
                # scores honest.
                "judge_provider": provider,
                "judge_model": judge_model,
                "configurations": [
                    config("prompt v1 (baseline)", generator_model, task.prompt_v1, "v1"),
                    config("prompt v2 (tightened)", generator_model, task.prompt_v2, "v2"),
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

        # Errors and flagged are separate columns on purpose: a configuration
        # can complete every call and still get most answers wrong.
        header = (
            f"\n{'Configuration':<24} {'Quality':>8} {'Scored by':>22} "
            f"{'Cost/req':>10} {'p95':>8} {'Errors':>7} {'Flagged':>8}"
        )
        print(header)
        print("-" * len(header))
        for m in body["metrics"]:
            print(
                f"{m['configuration_name']:<24} "
                f"{m['quality_score']:>7.1%} "
                f"{(m.get('primary_evaluator') or '-'):>22} "
                f"{m['avg_cost_per_request']:>10.5f} "
                f"{m['p95_latency_ms'] / 1000:>7.2f}s "
                f"{m['failure_rate']:>6.0%} "
                f"{m.get('flagged_rate', 0):>7.0%}"
            )
        if any(m["failure_categories"] for m in body["metrics"]):
            print("\nFlagged cases by category")
            for m in body["metrics"]:
                if m["failure_categories"]:
                    breakdown = ", ".join(
                        f"{k} {v}" for k, v in sorted(m["failure_categories"].items())
                    )
                    print(f"  {m['configuration_name']:<24} {breakdown}")

        for m in body["metrics"]:
            report = m.get("classification")
            if not report:
                continue
            print(f"\nPer-class breakdown — {m['configuration_name']}")
            print(f"  macro F1 {report['macro_f1']}   micro F1 {report['micro_f1']}")
            print(f"  {'class':<16}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}")
            for label in report["labels"]:
                invented = "" if label["support"] else "  (never a true label)"
                print(
                    f"  {label['label']:<16}{label['precision']:>8.2f}"
                    f"{label['recall']:>8.2f}{label['f1']:>8.2f}"
                    f"{label['support']:>9}{invented}"
                )

        recommendation = body["recommendation"]
        print(f"\nRecommendation: {recommendation['reason']}")
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
