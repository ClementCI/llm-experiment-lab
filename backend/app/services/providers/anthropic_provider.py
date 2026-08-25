import time
from typing import Any

import anthropic

from app.core.enums import ProviderName
from app.core.exceptions import ProviderError, ProviderTimeoutError, RateLimitError
from app.services.providers.base import GenerationParams, LLMResponse, Message
from app.services.providers.pricing import estimate_cost

JSON_FALLBACK_INSTRUCTION = (
    "Respond with a single valid JSON object and nothing else. "
    "Do not wrap it in markdown fences or add commentary."
)


class AnthropicProvider:
    """Adapter for the Anthropic Messages API (SDK 1.x).

    Notable differences from OpenAI that this adapter normalizes away:
    temperature/top_p/top_k no longer exist (reasoning depth is controlled by
    `effort`), and structured output requires an explicit JSON schema.
    """

    name = ProviderName.ANTHROPIC

    def __init__(self, api_key: str, timeout: float = 60.0, http_client: Any = None) -> None:
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = anthropic.AsyncAnthropic(**kwargs)

    async def generate(self, messages: list[Message], params: GenerationParams) -> LLMResponse:
        system = params.system
        output_config: dict[str, Any] = {}

        if params.effort:
            output_config["effort"] = params.effort

        if params.json_mode:
            if params.json_schema:
                output_config["format"] = {
                    "type": "json_schema",
                    "schema": params.json_schema,
                }
            else:
                # Without a schema the API cannot constrain the output, so fall
                # back to instructing the model and let the evaluator catch
                # any malformed result rather than pretending it is guaranteed.
                system = f"{system}\n\n{JSON_FALLBACK_INSTRUCTION}".strip()

        kwargs: dict[str, Any] = {
            "model": params.model,
            "max_tokens": params.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if system:
            kwargs["system"] = system
        if output_config:
            kwargs["output_config"] = output_config

        started = time.perf_counter()
        try:
            response = await self._client.messages.create(**kwargs)
        except anthropic.RateLimitError as exc:
            raise RateLimitError(str(exc)) from exc
        except anthropic.APITimeoutError as exc:
            raise ProviderTimeoutError(str(exc)) from exc
        except anthropic.APIError as exc:
            raise ProviderError(str(exc)) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        content = "".join(b.text for b in response.content if b.type == "text")
        usage = response.usage
        return LLMResponse(
            provider=self.name,
            model=response.model,
            content=content,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            latency_ms=latency_ms,
            estimated_cost=estimate_cost(
                self.name, params.model, usage.input_tokens, usage.output_tokens
            ),
            finish_reason=response.stop_reason,
            metadata={"response_id": response.id},
        )
