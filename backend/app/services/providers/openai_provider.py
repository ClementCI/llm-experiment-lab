import time
from typing import Any

import openai

from app.core.enums import ProviderName
from app.core.exceptions import ProviderError, ProviderTimeoutError, RateLimitError
from app.services.providers.base import (
    JSON_INSTRUCTION,
    GenerationParams,
    LLMResponse,
    Message,
)
from app.services.providers.pricing import estimate_cost


class OpenAIProvider:
    name = ProviderName.OPENAI

    def __init__(self, api_key: str, timeout: float = 60.0, http_client: Any = None) -> None:
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = openai.AsyncOpenAI(**kwargs)

    async def generate(self, messages: list[Message], params: GenerationParams) -> LLMResponse:
        system = params.system
        response_format: dict[str, Any] | None = None

        if params.json_mode:
            if params.json_schema:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "output",
                        "schema": params.json_schema,
                        "strict": True,
                    },
                }
            else:
                response_format = {"type": "json_object"}
                # OpenAI returns a 400 for json_object mode unless the word
                # "json" appears in the messages. Without a schema the caller's
                # prompt may never mention it, so the instruction has to be
                # added here rather than left to whoever wrote the template.
                system = f"{system or ''}\n\n{JSON_INSTRUCTION}".strip()

        payload: list[dict[str, str]] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend({"role": m.role, "content": m.content} for m in messages)

        kwargs: dict[str, Any] = {
            "model": params.model,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "messages": payload,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            raise RateLimitError(str(exc)) from exc
        except openai.APITimeoutError as exc:
            raise ProviderTimeoutError(str(exc)) from exc
        except openai.APIError as exc:
            raise ProviderError(str(exc)) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        choice = response.choices[0]
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        return LLMResponse(
            provider=self.name,
            model=response.model,
            content=choice.message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost=estimate_cost(self.name, params.model, input_tokens, output_tokens),
            finish_reason=choice.finish_reason,
            metadata={"response_id": response.id},
        )
