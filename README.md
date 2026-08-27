# LLM Experiment Lab

A production-oriented experimentation platform for benchmarking and optimizing LLM
applications across models, prompts, providers, quality, cost, and latency.

Instead of manually testing prompts and models, you define an LLM task, provide an
evaluation dataset and business constraints, and the platform determines which
configuration gives the best trade-off — and shows the measurements that prove it.

> **Status: MVP.** The core experiment pipeline works end to end. Auto-optimization,
> adversarial test generation, and caching are deliberately out of scope for this
> iteration (see [Roadmap](#roadmap)).

## What it does

```
Create experiment → Load dataset → Run N configurations in parallel
   → Evaluate (deterministic + LLM judge) → Aggregate metrics
   → Check constraints → Recommend the best valid configuration
```

## Screenshots

Every experiment lists its task, status, configuration count and best score —
here one benchmark per task type, each comparing two prompt versions.

![Experiment list](docs/screenshots/experiment-list.png)

The detail page leads with the recommendation and the measurements behind it.
The comparison table names the evaluator that produced each quality score, and
separates **Errors** (calls that did not complete) from **Flagged** (calls that
completed but were wrong) — a configuration can be 0% on the first while every
answer is wrong.

![Experiment detail](docs/screenshots/experiment-detail.png)

Classification adds per-class precision, recall and F1 with a confusion matrix.
Accuracy says how often a configuration is right; the matrix says *which classes
it confuses*. Below, the tightened prompt gets every case correct, so the whole
diagonal is green — when it does not, the off-diagonal cells name the mistake.

![Per-class performance and confusion matrix](docs/screenshots/classification-report.png)

The creation form adapts to the task type: choosing one loads that benchmark's
prompts, sets a realistic quality bar, and restricts the output format — only
extraction can be scored against JSON.

![New experiment form](docs/screenshots/new-experiment.png)

The recommendation is **deterministic**: constraints filter the candidates and the
stated priority order ranks the survivors. An LLM never picks the winner.

## Architecture

```
Next.js UI  →  FastAPI  →  Experiment Service
                               ↓
                     LangGraph Experiment Orchestrator
                               ↓
        Dataset Manager   Experiment Runner   Evaluation Engine
                               ↓
                        LLM Provider Layer
                    (Anthropic / OpenAI / ...)
                               ↓
                          PostgreSQL
```

LangGraph nodes stay thin — each delegates to a service in `app/services`, so the
graph reads as a description of the pipeline rather than a container for logic.

| Layer | Location | Responsibility |
|---|---|---|
| API | `app/api/` | FastAPI routers, request validation |
| Orchestration | `app/workflows/experiment_graph.py` | LangGraph state machine |
| Execution | `app/services/experiments/runner.py` | Parallel run execution, retries |
| Evaluation | `app/services/evaluations/` | Deterministic metrics + LLM judge |
| Selection | `app/services/experiments/recommendation.py` | Constraint checks, ranking |
| Providers | `app/services/providers/` | Vendor-agnostic LLM adapters |
| Persistence | `app/models/` | SQLAlchemy ORM |

## Quick start

```bash
cp .env.example .env   # then set ANTHROPIC_API_KEY
```

```bash
docker compose up --build
```

That builds both images, starts Postgres, applies migrations, and serves the UI at http://localhost:3000 and the API at http://localhost:8000 (docs at /docs).

Compose reads `.env` from the repo root, so `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`
are picked up automatically. `DATABASE_URL` in `.env` is ignored here — compose
sets it to the Postgres service explicitly.

The frontend needs **two** API addresses, because it fetches from two places:

| Variable | Used by | Value under compose |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | the browser | `http://localhost:8000` |
| `INTERNAL_API_URL` | Server Components | `http://backend:8000` |

Server Components run inside the frontend container, where `localhost` is that
container rather than the backend. The browser is not on the compose network and
can only use the published host port. Compose sets both; outside Docker
`INTERNAL_API_URL` is unset and both contexts share one address. Deploying the
two services separately means setting both.

The app starts **empty**. To populate it, run one of the four demos — each
creates its dataset, runs two prompt versions, and prints the comparison and
recommendation:

```bash
docker compose exec backend python scripts/demo_extraction.py
```

There is one per task type (`demo_extraction`, `demo_classification`,
`demo_generation`, `demo_qa`) — see [Task types](#task-types). With a provider key
configured they make real API calls; without one they run offline against the
deterministic mock, exercising the full pipeline either way.

Then reload `http://localhost:3000` to see the experiment, its per-configuration
metrics, failure analysis, and the recommendation.

To stop, and to discard the Postgres volume:

```bash
docker compose down -v
```

## Local development

```bash
cd backend && uv sync
```

```bash
cd backend && uv run uvicorn app.main:app --reload
```

```bash
cd backend && uv run pytest
```

The test suite mocks every provider and never touches an external API, so it runs
offline and in CI without keys.

### Frontend

```bash
cd frontend && npm install && npm run dev
```

Four screens, wired to the API: experiment list (with best score), experiment
creation, experiment detail (metrics, comparison, recommendation, failure
analysis), and dataset upload. A running experiment polls until it settles.

The configuration form adapts to the selected provider — Anthropic shows
`effort`, OpenAI shows `temperature` — so the payload can never carry a knob the
backend will reject.

### Running without provider keys

`scripts/seed_demo.py` falls back to the offline `mock` provider when no key is
configured, so a fresh clone can run the whole pipeline immediately:

```bash
cd backend && DATABASE_URL=sqlite+aiosqlite:///./dev.db uv run alembic upgrade head
```

```bash
cd backend && DATABASE_URL=sqlite+aiosqlite:///./dev.db uv run python scripts/seed_demo.py
```

The mock is not a stub replaying canned answers — it is a deliberately naive
rule-based extractor. **Only the model responses are offline; every score,
failure category, metric and recommendation is genuinely computed** by the same
code that runs against a real provider. Its mistakes are real mistakes: it takes
the first currency mentioned and the last decimal in the document, so it
genuinely fails the multi-currency, European-separator and credit-note cases in
the benchmark.

That also makes it usable as a baseline candidate in a real experiment. "Does the
LLM actually beat a regex?" is a fair question for an extraction task, and it
costs nothing to answer — the mock reports `$0` per request because it genuinely
has no API cost.

## Provider abstraction

Everything above the provider layer talks to one interface:

```python
class LLMProvider(Protocol):
    name: ProviderName
    async def generate(self, messages: list[Message], params: GenerationParams) -> LLMResponse: ...
```

Each adapter normalizes model name, token counts, latency, estimated cost, finish
reason, and errors into a single `LLMResponse`. Adding a provider means writing one
adapter — no changes to the runner, evaluators, or graph.

### Pricing

Cost is a first-class metric here, so a stale price table is a correctness problem.
Prices come from a **vendored snapshot** of LiteLLM's community-maintained price
map, refreshed on demand:

```bash
cd backend && uv run python scripts/sync_pricing.py
```

The snapshot is committed rather than fetched at runtime, so cost calculation is
deterministic, offline, and reproducible — an experiment's recorded cost must not
depend on what a remote file happened to say that day. Review the diff before
committing; a price change silently rewriting historical comparisons is exactly
what this project exists to catch.

Two consequences worth knowing:

- Upstream tracks **effective** pricing, including time-limited promotional rates
  (Sonnet 5 is currently at its intro rate, not list). Two runs of the same
  configuration either side of a price change record different costs. That is
  accurate, and it is why each run stores the cost computed at execution time
  rather than recomputing on read.
- An unpriced model estimates at `$0`, which would make it look infinitely cheap.
  `is_priced()` exists so cost comparisons can guard against that.

### Provider differences the layer hides

The two supported SDKs diverge in ways that matter for a benchmarking tool:

| | Anthropic | OpenAI |
|---|---|---|
| Sampling knob | none — `temperature` was **removed** from the API | `temperature` |
| Reasoning knob | `effort` (`low`…`max`) | n/a |
| Structured output | `json_schema` only (schema required) | `json_object` or `json_schema` |

Because a silently-ignored knob would make two configurations look identical and
quietly invalidate a comparison, configuration validation **rejects** a knob the
target provider does not support rather than dropping it.

## Task types

An experiment's task type is **not a label** — it selects the evaluators, decides
which metric headlines the result, validates the dataset shape, and chooses what
the LLM judge is asked about.

Each ships with its own dataset and a standalone demo script:

```bash
cd backend && uv run python scripts/demo_extraction.py
```

```bash
cd backend && uv run python scripts/demo_classification.py
```

```bash
cd backend && uv run python scripts/demo_generation.py
```

```bash
cd backend && uv run python scripts/demo_qa.py
```

| Script | Dataset | Headline metric |
|---|---|---|
| `demo_extraction.py` | 18 invoices | field accuracy + schema conformance |
| `demo_classification.py` | 18 support messages, 5 intents | accuracy + per-class P/R/F1 |
| `demo_generation.py` | 15 product specs | **LLM judge**, with ROUGE/BLEU alongside |
| `demo_qa.py` | 15 policy questions | **LLM judge**, with groundedness + citations |

Each runs two prompts differing only in how much guidance they give, so the
result is a like-for-like prompt comparison. All four share one implementation
(`seed_demo.py`), which also accepts `DEMO_TASK` if you prefer a single entry
point. With no provider key they run offline against the mock; the two judged
demos make twice as many API calls as their item count.

### `extraction` — pull structured fields out of a document

Dataset: [`extraction_invoices_v1.jsonl`](datasets/extraction_invoices_v1.jsonl), 18 invoices.

```json
{"input": "ACME Corp\nInvoice No: INV-2024-001\nTotal Due: 1200.00 EUR",
 "expected_output": {"invoice_number": "INV-2024-001", "total": 1200.00, "currency": "EUR"}}
```

`expected_output` **must be an object** — the dataset is rejected otherwise.
Scored by field-level accuracy (the fraction of expected fields matched), plus
schema conformance when the configuration declares a schema. The benchmark is
built to discriminate: multi-currency documents, European thousands separators,
totals that follow a credit note.

### `classification` — assign exactly one label

Dataset: [`classification_support_intent_v1.jsonl`](datasets/classification_support_intent_v1.jsonl), 18 support
messages across five intents.

```json
{"input": "I'd like to cancel my subscription.", "expected_output": "CANCELLATION"}
```

`expected_output` is the label as a plain string. Comparison is case- and
punctuation-insensitive, and a label wrapped as `{"label": "..."}` is unwrapped,
so a formatting difference is never reported as a misclassification.

Beyond accuracy you get **per-class precision, recall and F1 plus a confusion
matrix**. These are corpus-level — per case a classifier is only right or wrong —
so each run records its predicted and expected label and the report is built
during aggregation. Accuracy tells you how often a configuration is right; the
matrix tells you *which classes it confuses*, which is the part you can act on.
Labels the model invents show as support 0 and are excluded from macro-F1.

The benchmark includes the cases that separate a good router from a keyword
matcher: a cancellation that complains about billing, praise that mentions
delivery, a technical fault phrased as a threat to leave.

### `generation` — write free-form text

Dataset: [`generation_product_copy_v1.jsonl`](datasets/generation_product_copy_v1.jsonl),
15 product specs with reference copy.

```json
{"input": "Product: Aurora Desk Lamp\nSpecs: 5W LED, USB-C, 40cm reach",
 "expected_output": "The Aurora Desk Lamp puts 5W of LED light exactly where you need it..."}
```

**Headlined by the LLM judge.** ROUGE-1/2/L, BLEU and token-F1 run alongside, but
they cannot tell a correct paraphrase from a wrong answer, so letting them decide
would report confident nonsense. They stay because they are free and reproducible,
and they catch a configuration that has collapsed — empty output, echoed prompt,
wrong language — without waiting on a judge. A low-overlap failure is labelled as
*possibly a valid paraphrase* rather than asserted to be wrong.

### `question_answering` — answer from a supplied context

Dataset: [`question_answering_policy_v1.jsonl`](datasets/question_answering_policy_v1.jsonl), 15 policy questions.

```json
{"input": "Context:\n[1] Standard delivery takes 3-5 working days.\n[2] Express arrives next day.\nQuestion: How long is standard delivery?",
 "expected_output": "Standard delivery takes 3 to 5 working days. [1]"}
```

The context goes **in the input**, because the prompt template only receives
`{input}` — a context tucked away in metadata would never reach the model.
The reference answer is **plain text with inline `[n]` markers**, exactly the shape
the model produces. Expected citations are read from those markers by the same
rule applied to the model's answer, so both sides are parsed identically.

Scored on answer overlap, **groundedness**, and **citation F1**, headlined by the
judge. Groundedness asks whether the answer's content words (stopwords excluded)
appear in the context — it catches fabrication, but also penalises a heavy
paraphrase, so it is a separate signal rather than folded into correctness. An
ungrounded answer is flagged `hallucination`; a wrong or missing citation is
flagged `wrong_citation`.

The benchmark includes questions needing two passages combined, arithmetic over a
passage, and one that is **unanswerable from the context** — where the correct
behaviour is to say so, and any confident answer is a fabrication.

## Evaluation

Each task type is scored by metrics suited to it, rather than everything falling
through to exact match — which scores a correct paraphrase as zero.

| Task type | Output | Deterministic evaluator | Primary metric |
|---|---|---|---|
| Extraction | JSON + schema | field-level accuracy, JSON validity, schema conformance | deterministic |
| Classification | plain text | accuracy, plus per-class precision/recall/F1 and a confusion matrix | deterministic |
| Generation | plain text | ROUGE-1/2/L, BLEU, token-F1 | **LLM judge** |
| Question answering | plain text | answer token-F1, groundedness, citation F1 | **LLM judge** |

**Only extraction constrains its output.** The other three produce plain text — a
label, prose, an answer with inline `[n]` citations — and wrapping those in JSON
would add a parsing layer between the model and the metric without changing what
is measured. Selecting a task type in the UI sets the matching prompts, output
format and quality bar automatically.

**Generation and QA are headlined by the judge on purpose.** Lexical overlap
cannot tell a correct paraphrase from a wrong answer, so letting it decide those
task types would report confident nonsense. The overlap metrics still run
alongside — they are cheap, reproducible, and catch a configuration that has
collapsed (empty output, echoed prompt, wrong language) without waiting on a
judge. Every configuration reports which evaluator produced its score.

**Classification metrics are corpus-level.** Per case a classifier is simply
right or wrong; precision, recall and F1 need every prediction at once, so they
are computed during aggregation. Accuracy alone says how often a configuration
is right — the confusion matrix says *which classes it confuses*, which is
usually the part you can act on.

**Groundedness is lexical**, not entailment: it asks whether the answer's content
words appear in the supplied context, with stopwords excluded. That catches a
fabricated answer but also penalises a heavy paraphrase, so it is reported as a
separate signal rather than folded into correctness.

**LLM-as-a-judge** criteria adapt to the task — QA is judged on groundedness,
generation on clarity, classification on correctness alone — and it returns a
structured `{score, criteria, reason}`.

The lexical metrics are implemented in-repo rather than pulled from a library:
the definitions are short, standard packages disagree with each other on
tokenisation and smoothing, and an evaluation platform should be able to say
exactly what its numbers mean.

**Evaluator independence is enforced in code**, not by convention: the judge must
differ from the configuration under test, preferring a different provider entirely.
A model is never allowed to grade its own output. Every score records which
evaluator and which judge model produced it.

## Reproducibility

Configurations are **locked** the moment an experiment starts running. Each run
records the provider, model, prompt version, generation parameters, dataset item,
evaluator, evaluator version, token counts, cost, latency, retry count, and
timestamp — enough to reconstruct exactly how any number was produced.

## Error handling

Failures are recorded, never hidden. Runs terminate in one of:

`SUCCESS` · `FAILED` · `TIMEOUT` · `RATE_LIMITED` · `INVALID_OUTPUT`

Rate limits and timeouts retry with exponential backoff and jitter; a malformed
request (4xx) does not retry, since it will never succeed. A configuration that
errors on every case scores zero rather than being excluded from the comparison —
otherwise an unreliable configuration would look flawless.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/datasets` | Create a dataset from JSON |
| `POST` | `/datasets/upload` | Upload a JSONL dataset |
| `GET` | `/datasets/{id}` | Fetch a dataset with items |
| `POST` | `/experiments` | Create an experiment with configurations |
| `GET` | `/experiments` | List experiments |
| `POST` | `/experiments/{id}/run` | Start a run (returns `202`, executes in background) |
| `GET` | `/experiments/{id}/runs` | Per-case run records |
| `GET` | `/experiments/{id}/results` | Aggregated metrics + recommendation |
| `GET` | `/experiments/{id}/failures` | Failed cases with expected vs. actual |

## Metrics

- **Quality** — primary task metric, failure rate, schema validity
- **Performance** — average, p50, and p95 latency
- **Cost** — input/output tokens, cost per request, total experiment cost
- **Reliability** — API failures, retries, timeouts, malformed outputs

## Testing

```bash
cd backend && uv run pytest              # everything
cd backend && uv run pytest tests/unit   # pure logic: metrics, cost, evaluators, ranking
```

**No test can reach the network.** An autouse fixture blocks outbound sockets and
fails loudly on any attempt, so the suite runs offline and in CI without keys, and
a stray real client can never quietly bill an API or turn CI red because a vendor
is down. Dedicated tests assert the guard actually fires — a fixture that never
triggers looks identical to one that is not installed.

Provider adapters are tested against injected `httpx2.MockTransport` fakes (both
SDKs run on `httpx2`, so `respx` cannot intercept them). Workflow tests exercise the
whole graph against fake providers and assert on persisted rows.

### Running against Postgres

Tests default to in-memory SQLite. Point them at Postgres with:

```bash
cd backend && TEST_DATABASE_URL=postgresql+asyncpg://lab:lab@localhost:5432/llm_experiment_lab uv run pytest -q
```

CI runs the suite **twice, once per engine**. SQLite is what every developer gets
locally; Postgres is what production runs. Testing only one lets the other rot, and
they genuinely differ — timezone handling (`timestamptz` versus naive), `VARCHAR`
length enforcement, and UUID storage all behave differently.

The variable is deliberately **not** `DATABASE_URL`: these fixtures drop and
recreate every table, and `DATABASE_URL` routinely points at a real development
database. A safety rail additionally refuses any non-local host, because a typo
there is unrecoverable.

## Roadmap

**Next — evaluation gaps that remain.**

- **Semantic similarity via embeddings.** The judge covers semantics today;
  embedding cosine would add a cheap deterministic signal that recognises a
  paraphrase, which no lexical metric can. Deferred because Anthropic has no
  embeddings endpoint, so it would be OpenAI-only and would put a network call
  inside an evaluator.
- **Cost accounting for judge calls.** They are recorded per evaluation but not
  added to a run's cost, so a cheap generator paired with an expensive judge
  under-reports. On one measured run the judge cost roughly 40x the generation.
- **Corpus-level BLEU.** Sentence BLEU averaged across a dataset is what is
  reported; that is a different statistic from corpus BLEU and will not match
  tools that quote it.
- **Entailment-based groundedness.** The lexical measure penalises a correct
  heavy paraphrase; a natural-language-inference check would not.

**Next — more providers, including local models.** The provider abstraction exists
precisely so this is additive, and it is the most direct way to prove that claim:

- **Google Gemini** and **Groq** as native adapters.
- **Local inference** via **Ollama**, **vLLM**, **LM Studio**, or **llama.cpp**.
  These mostly expose OpenAI-compatible endpoints, so the work is largely making
  `base_url` configurable on `OpenAIProvider` and registering the endpoint as a
  distinct provider — not writing a new adapter per runtime.
- **Any OpenAI-compatible gateway** (OpenRouter, Together, Fireworks, Azure
  OpenAI) falls out of the same change.

Local models are a genuinely interesting case for this platform rather than just
another integration. Their marginal API cost is zero, which makes the quality/cost
axis behave differently: a self-hosted 8B model that scores 91% at no per-request
cost may beat a hosted model at 96% once a cost constraint is real. Benchmarking
that trade-off honestly — against the same dataset, evaluators, and constraints —
is exactly the question the lab is built to answer. It also needs care: `$0` per
request is not free, so cost accounting should eventually model amortised compute
rather than reporting zero.

**Phase 2** — adversarial test generation, LLM failure clustering, prompt-version
management, response caching, Pareto frontier visualization, provider fallback.

**Phase 3** — auto-optimization agent (propose prompt → evaluate → accept/reject with
regression guards), model routing, CI integration that fails a build on quality
regression.

## License

[MIT](LICENSE) — Copyright (c) 2026 Clément Corbeau--Izorche.

Use it, change it, ship it commercially; just keep the copyright notice.
