from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.core.enums import ProviderName

# Appended to the system prompt when JSON output is requested without a schema.
#
# Both providers need it, for different reasons. Anthropic cannot constrain the
# output at all without a schema, so this is the only thing asking for JSON.
# OpenAI *rejects* `response_format: json_object` outright unless the word
# "json" appears somewhere in the messages, so omitting it is a hard 400.
JSON_INSTRUCTION = (
    "Respond with a single valid JSON object and nothing else. "
    "Do not wrap it in markdown fences or add commentary."
)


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
