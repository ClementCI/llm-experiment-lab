from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.core.enums import ProviderName


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class GenerationParams:
    model: str
    max_tokens: int = 1024
    system: str | None = None
    json_mode: bool = False
    # Structured output. Anthropic only supports schema-constrained JSON, so a
    # schema here is what turns json_mode into a real guarantee rather than a
    # prompt-level request.
    json_schema: dict[str, Any] | None = None
    # OpenAI-style sampling knob. Anthropic 1.x removed temperature entirely.
    temperature: float = 0.0
    # Anthropic-style reasoning knob: low | medium | high | xhigh | max.
    effort: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    provider: ProviderName
    model: str
    content: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost: float
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    name: ProviderName

    async def generate(self, messages: list[Message], params: GenerationParams) -> LLMResponse: ...
