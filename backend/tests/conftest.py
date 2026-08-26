import os
import socket
import uuid
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.enums import ProviderName
from app.db.base import Base
from app.db.session import get_session
from app.main import app
from app.services.providers.base import GenerationParams, LLMResponse, Message

SQLITE_MEMORY = "sqlite+aiosqlite:///:memory:"

# Deliberately *not* DATABASE_URL. These fixtures drop and recreate every table,
# and DATABASE_URL routinely points at a real development database — reusing it
# would wipe it the first time someone ran the suite. CI sets this explicitly to
# its Postgres service so the same tests run on the engine production uses.
TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL") or SQLITE_MEMORY

# Hosts a throwaway test database may live on. Anything else is refused rather
# than dropped, since a typo here is unrecoverable.
_LOCAL_DB_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1", "db", "postgres"})

# Loopback stays open: asyncio's event loop uses a local socketpair internally,
# and blocking it would break the test runner rather than any provider call.
_ALLOWED_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "0.0.0.0"})


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to reach the network.

    Provider calls are supposed to go through injected fakes or a mock
    transport. Relying on nobody accidentally constructing a real client is a
    convention; this makes it enforceable, so a test can never quietly bill a
    real API or turn CI red because a vendor is down.
    """
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else None
        if host not in _ALLOWED_HOSTS:
            raise RuntimeError(
                f"Blocked outbound network call to {address!r} during tests. "
                "Use a FakeProvider or an injected httpx2.MockTransport instead."
            )
        return real_connect(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


class FakeProvider:
    """Deterministic stand-in for a real provider.

    `responses` maps a dataset item's input text to the content to return, so a
    test can make one configuration right and another wrong without any network.
    """

    def __init__(
        self,
        name: ProviderName = ProviderName.MOCK,
        responses: dict[str, str] | None = None,
        default: str = "",
        latency_ms: float = 100.0,
        unit_cost: float = 0.001,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.responses = responses or {}
        self.default = default
        self.latency_ms = latency_ms
        self.unit_cost = unit_cost
        self.error = error
        self.calls: list[tuple[list[Message], GenerationParams]] = []

    async def generate(self, messages: list[Message], params: GenerationParams) -> LLMResponse:
        self.calls.append((messages, params))
        if self.error is not None:
            raise self.error
        prompt = messages[-1].content
        content = next(
            (v for k, v in self.responses.items() if k in prompt),
            self.default,
        )
        return LLMResponse(
            provider=self.name,
            model=params.model,
            content=content,
            input_tokens=100,
            output_tokens=50,
            latency_ms=self.latency_ms,
            estimated_cost=self.unit_cost,
            finish_reason="end_turn",
        )


def _assert_safe_to_drop(url: str) -> None:
    """Refuse to run destructive fixtures against a non-local database."""
    if url.startswith("sqlite"):
        return
    host = (urlparse(url).hostname or "").lower()
    if host not in _LOCAL_DB_HOSTS:
        raise RuntimeError(
            f"TEST_DATABASE_URL points at host {host!r}. These fixtures drop every "
            "table, so only local throwaway databases are allowed."
        )


def _engine_kwargs(url: str) -> dict:
    if url.startswith("sqlite"):
        # SQLite in-memory relies on the default StaticPool: swapping it out
        # would give every connection its own empty database.
        return {}
    # asyncpg connections are bound to the event loop that opened them, and the
    # loop is per-test. NullPool guarantees no connection outlives its loop.
    return {"poolclass": NullPool}


@pytest_asyncio.fixture
async def engine():
    _assert_safe_to_drop(TEST_DATABASE_URL)
    engine = create_async_engine(TEST_DATABASE_URL, **_engine_kwargs(TEST_DATABASE_URL))
    async with engine.begin() as conn:
        # Drop first so a previous crashed run cannot leak state into this one.
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def sessionmaker_(engine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


@pytest_asyncio.fixture
async def session(sessionmaker_) -> AsyncIterator[AsyncSession]:
    async with sessionmaker_() as s:
        yield s


@pytest_asyncio.fixture
async def client(sessionmaker_) -> AsyncIterator[AsyncClient]:
    async def override() -> AsyncIterator[AsyncSession]:
        async with sessionmaker_() as s:
            yield s

    app.dependency_overrides[get_session] = override
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest.fixture
def new_uuid():
    return uuid.uuid4
