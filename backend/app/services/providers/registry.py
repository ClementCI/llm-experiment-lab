import asyncio
import random

from app.core.config import get_settings
from app.core.enums import ProviderName
from app.core.exceptions import ProviderError, ProviderTimeoutError, RateLimitError
from app.services.providers.anthropic_provider import AnthropicProvider
from app.services.providers.base import GenerationParams, LLMProvider, LLMResponse, Message
from app.services.providers.mock_provider import MockProvider
from app.services.providers.openai_provider import OpenAIProvider


class ProviderRegistry:
    """Lazily builds and caches one client per provider."""

    def __init__(self) -> None:
        self._providers: dict[ProviderName, LLMProvider] = {}

    def register(self, provider: LLMProvider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: ProviderName) -> LLMProvider:
        if name in self._providers:
            return self._providers[name]

        settings = get_settings()
        timeout = settings.request_timeout_seconds
        if name == ProviderName.MOCK:
            # No key, no network, no cost. Available unconditionally because it
            # cannot reach anything — using it requires explicitly selecting the
            # mock provider on a configuration.
            provider: LLMProvider = MockProvider()
        elif name == ProviderName.ANTHROPIC:
            if not settings.anthropic_api_key:
                raise ProviderError("ANTHROPIC_API_KEY is not configured")
            provider = AnthropicProvider(settings.anthropic_api_key, timeout)
        elif name == ProviderName.OPENAI:
            if not settings.openai_api_key:
                raise ProviderError("OPENAI_API_KEY is not configured")
            provider = OpenAIProvider(settings.openai_api_key, timeout)
        else:
            raise ProviderError(f"No provider registered for {name}")

        self._providers[name] = provider
        return provider


async def generate_with_retry(
    provider: LLMProvider,
    messages: list[Message],
    params: GenerationParams,
    max_retries: int,
) -> tuple[LLMResponse, int]:
    """Call a provider with exponential backoff on rate limits and timeouts.

    Returns the response plus the number of retries actually performed so the
    reliability metrics can distinguish a clean call from a recovered one.
    """
    attempt = 0
    while True:
        try:
            return await provider.generate(messages, params), attempt
        except (RateLimitError, ProviderTimeoutError):
            if attempt >= max_retries:
                raise
            delay = (2**attempt) + random.uniform(0, 0.5)
            await asyncio.sleep(delay)
            attempt += 1


_registry = ProviderRegistry()


def get_registry() -> ProviderRegistry:
    return _registry
