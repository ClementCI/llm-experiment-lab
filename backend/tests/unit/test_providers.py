"""Provider adapter tests.

Both SDKs run on httpx2, so requests are intercepted by injecting an
httpx2.MockTransport rather than with respx (which patches httpx 0.x and would
silently see no traffic at all).
"""

import json

import httpx2
import pytest

from app.core.enums import ProviderName
from app.core.exceptions import ProviderError, RateLimitError
from app.services.providers.anthropic_provider import AnthropicProvider
from app.services.providers.base import GenerationParams, Message
from app.services.providers.openai_provider import OpenAIProvider
from app.services.providers.pricing import estimate_cost
from app.services.providers.registry import generate_with_retry

ANTHROPIC_BODY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": '{"total": 42}'}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 120, "output_tokens": 30},
}

OPENAI_BODY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": '{"total": 42}'},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
}

MESSAGES = [Message(role="user", content="Extract the total")]


class Recorder:
    """Captures outgoing requests and replays queued responses."""

    def __init__(self, *responses: tuple[int, dict]) -> None:
        self.queue = list(responses) or [(200, {})]
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        status, body = self.queue[0] if len(self.queue) == 1 else self.queue.pop(0)
        return httpx2.Response(status, json=body)

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].content.decode())


def anthropic_provider(recorder: Recorder) -> AnthropicProvider:
    return AnthropicProvider(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )


def openai_provider(recorder: Recorder) -> OpenAIProvider:
    return OpenAIProvider(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )


class TestAnthropicProvider:
    async def test_normalizes_response_into_llm_response(self):
        recorder = Recorder((200, ANTHROPIC_BODY))
        result = await anthropic_provider(recorder).generate(
            MESSAGES, GenerationParams(model="claude-haiku-4-5", max_tokens=100)
        )

        assert result.provider is ProviderName.ANTHROPIC
        assert result.content == '{"total": 42}'
        assert result.input_tokens == 120
        assert result.output_tokens == 30
        assert result.finish_reason == "end_turn"
        assert result.estimated_cost == pytest.approx(
            estimate_cost(ProviderName.ANTHROPIC, "claude-haiku-4-5", 120, 30)
        )
        assert result.estimated_cost > 0
        assert result.latency_ms > 0

    async def test_never_sends_temperature(self):
        # The Anthropic API removed sampling params; sending one is a 400.
        recorder = Recorder((200, ANTHROPIC_BODY))
        await anthropic_provider(recorder).generate(
            MESSAGES, GenerationParams(model="claude-haiku-4-5", temperature=0.7)
        )
        assert "temperature" not in recorder.body()

    async def test_effort_is_sent_via_output_config(self):
        recorder = Recorder((200, ANTHROPIC_BODY))
        await anthropic_provider(recorder).generate(
            MESSAGES, GenerationParams(model="claude-haiku-4-5", effort="low")
        )
        assert recorder.body()["output_config"]["effort"] == "low"

    async def test_json_mode_with_schema_uses_structured_output(self):
        schema = {"type": "object", "properties": {"total": {"type": "number"}}}
        recorder = Recorder((200, ANTHROPIC_BODY))
        await anthropic_provider(recorder).generate(
            MESSAGES,
            GenerationParams(model="claude-haiku-4-5", json_mode=True, json_schema=schema),
        )

        fmt = recorder.body()["output_config"]["format"]
        assert fmt["type"] == "json_schema"
        assert fmt["schema"] == schema

    @pytest.mark.parametrize("system", [None, "You extract invoices."])
    async def test_json_mode_without_schema_falls_back_to_instruction(self, system):
        recorder = Recorder((200, ANTHROPIC_BODY))
        await anthropic_provider(recorder).generate(
            MESSAGES,
            GenerationParams(model="claude-haiku-4-5", json_mode=True, system=system),
        )

        body = recorder.body()
        # No schema means the API cannot constrain output, so the adapter must
        # not claim a json_schema format it has no schema for.
        assert "format" not in body.get("output_config", {})
        assert "JSON" in body["system"]
        if system:
            assert system in body["system"]

    async def test_rate_limit_is_translated_to_domain_error(self):
        recorder = Recorder((429, {"error": {"message": "slow down"}}))
        with pytest.raises(RateLimitError):
            await anthropic_provider(recorder).generate(
                MESSAGES, GenerationParams(model="claude-haiku-4-5")
            )

    async def test_server_error_is_translated_to_domain_error(self):
        recorder = Recorder((500, {"error": {"message": "boom"}}))
        with pytest.raises(ProviderError):
            await anthropic_provider(recorder).generate(
                MESSAGES, GenerationParams(model="claude-haiku-4-5")
            )


class TestOpenAIProvider:
    async def test_normalizes_response_into_llm_response(self):
        recorder = Recorder((200, OPENAI_BODY))
        result = await openai_provider(recorder).generate(
            MESSAGES, GenerationParams(model="gpt-4o-mini")
        )

        assert result.provider is ProviderName.OPENAI
        assert result.content == '{"total": 42}'
        assert result.input_tokens == 120
        assert result.output_tokens == 30
        assert result.finish_reason == "stop"
        assert result.estimated_cost == pytest.approx(
            estimate_cost(ProviderName.OPENAI, "gpt-4o-mini", 120, 30)
        )
        assert result.estimated_cost > 0

    async def test_sends_temperature(self):
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES, GenerationParams(model="gpt-4o-mini", temperature=0.7)
        )
        assert recorder.body()["temperature"] == 0.7

    async def test_system_prompt_becomes_a_system_message(self):
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES, GenerationParams(model="gpt-4o-mini", system="You extract invoices.")
        )

        messages = recorder.body()["messages"]
        assert messages[0] == {"role": "system", "content": "You extract invoices."}

    async def test_json_mode_without_schema_uses_json_object(self):
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES, GenerationParams(model="gpt-4o-mini", json_mode=True)
        )
        assert recorder.body()["response_format"] == {"type": "json_object"}

    @pytest.mark.parametrize("system", [None, "You extract invoices."])
    async def test_json_object_mode_always_mentions_json_in_messages(self, system):
        """OpenAI 400s on json_object mode unless the messages contain "json".

        The caller's prompt template may never say it — the UI's default does
        not — so the adapter has to guarantee it. A mock transport returns 200
        regardless, which is exactly why this asserts the request shape rather
        than trusting the response.
        """
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES,
            GenerationParams(model="gpt-4o-mini", json_mode=True, system=system),
        )

        body = recorder.body()
        assert body["response_format"] == {"type": "json_object"}
        combined = " ".join(m["content"] for m in body["messages"]).lower()
        assert "json" in combined

    async def test_json_object_mode_keeps_the_callers_system_prompt(self):
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES,
            GenerationParams(model="gpt-4o-mini", json_mode=True, system="You extract invoices."),
        )
        system_message = recorder.body()["messages"][0]["content"]
        assert "You extract invoices." in system_message

    async def test_schema_mode_does_not_need_the_instruction(self):
        # json_schema constrains the output directly, so the prompt is left alone.
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES,
            GenerationParams(
                model="gpt-4o-mini",
                json_mode=True,
                json_schema={"type": "object", "properties": {}},
                system="You extract invoices.",
            ),
        )
        assert recorder.body()["messages"][0]["content"] == "You extract invoices."

    async def test_json_mode_with_schema_uses_json_schema(self):
        schema = {"type": "object", "properties": {"total": {"type": "number"}}}
        recorder = Recorder((200, OPENAI_BODY))
        await openai_provider(recorder).generate(
            MESSAGES,
            GenerationParams(model="gpt-4o-mini", json_mode=True, json_schema=schema),
        )

        fmt = recorder.body()["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["schema"] == schema

    async def test_rate_limit_is_translated_to_domain_error(self):
        recorder = Recorder((429, {"error": {"message": "slow down"}}))
        with pytest.raises(RateLimitError):
            await openai_provider(recorder).generate(
                MESSAGES, GenerationParams(model="gpt-4o-mini")
            )


class TestRetry:
    async def test_retries_rate_limit_then_succeeds(self, monkeypatch):
        monkeypatch.setattr("asyncio.sleep", _no_sleep)
        recorder = Recorder(
            (429, {"error": {"message": "slow"}}),
            (200, ANTHROPIC_BODY),
        )

        response, retries = await generate_with_retry(
            anthropic_provider(recorder),
            MESSAGES,
            GenerationParams(model="claude-haiku-4-5"),
            max_retries=3,
        )

        assert response.content == '{"total": 42}'
        assert retries == 1
        assert recorder.call_count == 2

    async def test_gives_up_after_max_retries(self, monkeypatch):
        monkeypatch.setattr("asyncio.sleep", _no_sleep)
        recorder = Recorder((429, {"error": {"message": "slow"}}))

        with pytest.raises(RateLimitError):
            await generate_with_retry(
                anthropic_provider(recorder),
                MESSAGES,
                GenerationParams(model="claude-haiku-4-5"),
                max_retries=2,
            )
        assert recorder.call_count == 3  # initial attempt + 2 retries

    async def test_does_not_retry_a_non_retryable_error(self, monkeypatch):
        monkeypatch.setattr("asyncio.sleep", _no_sleep)
        recorder = Recorder((400, {"error": {"message": "bad request"}}))

        with pytest.raises(ProviderError):
            await generate_with_retry(
                anthropic_provider(recorder),
                MESSAGES,
                GenerationParams(model="claude-haiku-4-5"),
                max_retries=3,
            )
        # A malformed request will never succeed on retry, so burn no quota on it.
        assert recorder.call_count == 1


async def _no_sleep(_seconds):
    return None
