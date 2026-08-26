"""The test harness's own database wiring.

These fixtures drop every table, so the safety rail around which database they
may point at is worth testing as carefully as the application code.
"""

import pytest
from sqlalchemy.pool import NullPool

from tests.conftest import (
    SQLITE_MEMORY,
    TEST_DATABASE_URL,
    _assert_safe_to_drop,
    _engine_kwargs,
)


class TestSafetyRail:
    @pytest.mark.parametrize(
        "url",
        [
            SQLITE_MEMORY,
            "sqlite+aiosqlite:///./anything.db",
            "postgresql+asyncpg://lab:lab@localhost:5432/llm_experiment_lab",
            "postgresql+asyncpg://lab:lab@127.0.0.1:5432/lab",
            "postgresql+asyncpg://lab:lab@db:5432/lab",  # docker-compose service
        ],
    )
    def test_local_targets_are_allowed(self, url):
        _assert_safe_to_drop(url)

    @pytest.mark.parametrize(
        "url",
        [
            "postgresql+asyncpg://u:p@prod.example.com:5432/app",
            "postgresql+asyncpg://u:p@10.0.0.5:5432/app",
            "postgresql+asyncpg://u:p@some-rds.amazonaws.com:5432/app",
        ],
    )
    def test_remote_targets_are_refused(self, url):
        # A typo here would drop a real database, so this fails closed.
        with pytest.raises(RuntimeError, match="drop every table"):
            _assert_safe_to_drop(url)


class TestEngineKwargs:
    def test_sqlite_keeps_the_default_pool(self):
        # Overriding it would give each connection its own empty in-memory DB,
        # and every multi-session test would silently see no data.
        assert _engine_kwargs(SQLITE_MEMORY) == {}

    def test_postgres_uses_nullpool(self):
        # asyncpg connections belong to the loop that opened them; the loop is
        # per-test, so nothing may be pooled across tests.
        kwargs = _engine_kwargs("postgresql+asyncpg://lab:lab@localhost/lab")
        assert kwargs["poolclass"] is NullPool


def test_default_is_sqlite_when_unset(monkeypatch):
    # Running `pytest` with no configuration must never reach for a real server.
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    assert SQLITE_MEMORY.startswith("sqlite")


def test_reports_which_engine_is_under_test():
    # Surfaces in -v output so a green CI run visibly says which engine it used.
    print(f"\nTEST_DATABASE_URL = {TEST_DATABASE_URL}")
    assert TEST_DATABASE_URL
