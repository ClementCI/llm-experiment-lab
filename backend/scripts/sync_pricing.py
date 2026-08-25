"""Refresh the vendored model pricing snapshot.

Pricing is sourced from LiteLLM's community-maintained price map, which tracks
provider price changes far more reliably than a hand-written table. We vendor a
filtered snapshot rather than fetching at runtime so that cost calculation stays
deterministic, offline, and reproducible — an experiment's recorded cost must not
depend on what a remote file said the day it happened to run.

    uv run python scripts/sync_pricing.py

Review the resulting diff before committing: a price change silently altering
historical comparisons is exactly what this project exists to catch.
"""

import json
import sys
import urllib.request
from pathlib import Path

SOURCE_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "app/services/providers/model_prices.json"

# Only these providers are supported today; filtering keeps the snapshot small
# enough to actually read in a code review.
WANTED_PROVIDERS = {"anthropic", "openai"}


def fetch() -> dict:
    print(f"Fetching {SOURCE_URL}")
    with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
        return json.load(response)


def filter_models(raw: dict) -> dict:
    kept: dict[str, dict] = {}
    for name, spec in raw.items():
        if not isinstance(spec, dict):
            continue
        provider = spec.get("litellm_provider")
        if provider not in WANTED_PROVIDERS:
            continue
        if spec.get("mode") != "chat":
            continue
        input_cost = spec.get("input_cost_per_token")
        output_cost = spec.get("output_cost_per_token")
        if input_cost is None or output_cost is None:
            continue
        # Store per-million to match how prices are published and reasoned about.
        kept[name] = {
            "provider": provider,
            "input_per_mtok": round(float(input_cost) * 1_000_000, 6),
            "output_per_mtok": round(float(output_cost) * 1_000_000, 6),
        }
    return dict(sorted(kept.items()))


def main() -> int:
    try:
        raw = fetch()
    except Exception as exc:  # noqa: BLE001 - surface any network/parse failure plainly
        print(f"Failed to fetch pricing data: {exc}", file=sys.stderr)
        return 1

    models = filter_models(raw)
    if not models:
        print("Refusing to write an empty snapshot", file=sys.stderr)
        return 1

    SNAPSHOT_PATH.write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(models)} models to {SNAPSHOT_PATH.relative_to(Path.cwd())}")

    # Flag overrides that upstream now covers, so they can be pruned.
    from app.services.providers.pricing import PRICE_OVERRIDES

    now_upstream = [name for name in PRICE_OVERRIDES if name in models]
    if now_upstream:
        print("\nThese local overrides are now present upstream — consider removing them:")
        for name in now_upstream:
            local = PRICE_OVERRIDES[name]
            remote = models[name]
            print(
                f"  {name}: local {local[0]}/{local[1]} "
                f"vs upstream {remote['input_per_mtok']}/{remote['output_per_mtok']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
