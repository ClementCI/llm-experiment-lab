# Screenshots

The four images referenced from the project README live here. They are not
generated — capture them by hand so they show a real run rather than a mock-up.

## Getting clean data first

The list screenshot shows every experiment in the database, so start from an
empty one. From the repository root:

```bash
cd backend && rm -f shots.db && DATABASE_URL=sqlite+aiosqlite:///./shots.db uv run alembic upgrade head
```

Then serve that database, leaving it running:

```bash
cd backend && DATABASE_URL=sqlite+aiosqlite:///./shots.db uv run uvicorn app.main:app --port 8000
```

In a second terminal, populate it. Two tasks are enough to show both the
deterministic and the judged paths, and classification is the one that produces
a confusion matrix:

```bash
cd backend && DATABASE_URL=sqlite+aiosqlite:///./shots.db uv run python scripts/demo_extraction.py
```

```bash
cd backend && DATABASE_URL=sqlite+aiosqlite:///./shots.db uv run python scripts/demo_classification.py
```

With a provider key these make real calls, a few cents in total. Without one
they run against the mock, which is honest but scores everything poorly and
makes a dull screenshot.

Then start the UI and browse to it:

```bash
cd frontend && npm run dev
```

## What to capture

Use a window around **1400px wide**, and the browser's own full-page capture
where the content is taller than the viewport. Save as PNG with these exact
names — the project README links to them.

| File | Page | Should show |
|---|---|---|
| `experiment-list.png` | `/` | Both experiments with task, status, config count and best score |
| `experiment-detail.png` | the extraction experiment | Stat row, recommendation card, and the configuration comparison table |
| `classification-report.png` | the classification experiment, scrolled to *Per-class performance* | Per-class precision/recall/F1 and the confusion matrix |
| `new-experiment.png` | `/experiments/new` | The form with a non-extraction task selected, so the schema field is hidden and the output format is locked to Text |

Dark is the only theme, so no light-mode variants are needed.
