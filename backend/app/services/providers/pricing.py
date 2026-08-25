"""Model pricing and per-provider generation capabilities.

Prices come from a vendored snapshot of LiteLLM's community-maintained price map
(`model_prices.json`, refreshed by `scripts/sync_pricing.py`), with a small local
override table for models the upstream map does not carry yet.

Cost calculation is a pure function over that static data: no network access, so
an experiment's recorded cost is reproducible and the test suite runs offline.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.enums import ProviderName

SNAPSHOT_PATH = Path(__file__).with_name("model_prices.json")


@dataclass(frozen=True)
class ModelSpec:
    input_per_mtok: float
    output_per_mtok: float


# Which generation knob each provider accepts. The Anthropic SDK (1.x) removed
# temperature/top_p/top_k and exposes `effort` instead, so a temperature set on
# an Anthropic configuration would be silently ignored — configuration
# validation rejects it rather than letting it skew an experiment.
PROVIDERS_SUPPORTING_TEMPERATURE = frozenset({ProviderName.OPENAI, ProviderName.MOCK})
PROVIDERS_SUPPORTING_EFFORT = frozenset({ProviderName.ANTHROPIC, ProviderName.MOCK})

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


# Escape hatch for models the upstream price map does not carry yet, as
# (input, output) USD per 1M tokens. Currently empty — upstream covers every
# supported model. `scripts/sync_pricing.py` reports entries upstream has since
# picked up, so this stays pruned.
#
# Note that upstream tracks *effective* pricing, including time-limited
# promotional rates. Two runs of the same configuration either side of a price
# change will therefore record different costs. That is accurate rather than a
# bug, but it is why each run stores the cost computed at execution time instead
# of recomputing it on read.
PRICE_OVERRIDES: dict[str, tuple[float, float]] = {}


@lru_cache
def _snapshot() -> dict[str, ModelSpec]:
    """Load the vendored snapshot, layering local overrides on top."""
    models: dict[str, ModelSpec] = {}
    if SNAPSHOT_PATH.exists():
        raw = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        for name, spec in raw.items():
            models[name] = ModelSpec(
                input_per_mtok=float(spec["input_per_mtok"]),
                output_per_mtok=float(spec["output_per_mtok"]),
            )
    for name, (input_cost, output_cost) in PRICE_OVERRIDES.items():
        models[name] = ModelSpec(input_cost, output_cost)
    return models


def _candidate_keys(provider: ProviderName, model: str) -> tuple[str, ...]:
    # Upstream keys are sometimes bare ("gpt-4o") and sometimes namespaced
    # ("anthropic/claude-..."), so try both spellings.
    return (model, f"{provider.value}/{model}")


def get_model_spec(provider: ProviderName, model: str) -> ModelSpec | None:
    """Return the price spec, or None when the model is not priced."""
    models = _snapshot()
    for key in _candidate_keys(provider, model):
        if key in models:
            return models[key]
    return None


def is_priced(provider: ProviderName, model: str) -> bool:
    return get_model_spec(provider, model) is not None


def estimate_cost(
    provider: ProviderName, model: str, input_tokens: int, output_tokens: int
) -> float:
    """Estimate call cost in USD.

    An unknown model yields 0.0 rather than raising, so one unpriced model can
    never abort a whole experiment. Callers that compare configurations on cost
    should check `is_priced` first — a silent $0 would otherwise make an
    unpriced model look infinitely cheap.
    """
    spec = get_model_spec(provider, model)
    if spec is None:
        return 0.0
    return (input_tokens * spec.input_per_mtok + output_tokens * spec.output_per_mtok) / 1_000_000
