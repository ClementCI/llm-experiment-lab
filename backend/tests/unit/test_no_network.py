"""Guards that the suite cannot make real API calls.

Without these, `block_external_network` could silently stop working — a fixture
that never fires looks identical to one that is not installed.
"""

import socket

import pytest

from app.core.exceptions import ProviderError
from app.services.providers.anthropic_provider import AnthropicProvider
from app.services.providers.base import GenerationParams, Message
from app.services.providers.openai_provider import OpenAIProvider


def test_raw_socket_to_the_internet_is_blocked():
    with pytest.raises(RuntimeError, match="Blocked outbound network call"):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("api.anthropic.com", 443))


def test_loopback_is_still_allowed():
    # asyncio and the ASGI test client depend on loopback; blocking it would
    # break the runner rather than prevent a provider call.
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.connect(server.getsockname())
        client.close()
    finally:
        server.close()


class TestUnmockedProvidersCannotCallOut:
    """A provider built without an injected transport must fail, not dial out."""

    async def test_anthropic_without_mock_transport_is_blocked(self):
        provider = AnthropicProvider(api_key="not-a-real-key")
        with pytest.raises((ProviderError, RuntimeError)):
            await provider.generate(
                [Message(role="user", content="hi")],
                GenerationParams(model="claude-haiku-4-5"),
            )

    async def test_openai_without_mock_transport_is_blocked(self):
        provider = OpenAIProvider(api_key="not-a-real-key")
        with pytest.raises((ProviderError, RuntimeError)):
            await provider.generate(
                [Message(role="user", content="hi")],
                GenerationParams(model="gpt-4o-mini"),
            )
