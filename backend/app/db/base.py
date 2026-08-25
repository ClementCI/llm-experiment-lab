import enum
import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, Enum, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(primary_key=True, default=uuid.uuid4)


def enum_column(enum_class: type[enum.Enum], length: int = 50) -> Enum:
    """Portable enum column that round-trips to real enum members.

    Stored as VARCHAR holding the enum *value* (not its name, which is
    SQLAlchemy's default) so the database is readable and matches the JSON the
    API emits. Loading yields enum members, so service code can rely on
    `.value` and identity comparisons instead of bare strings.
    """
    return Enum(
        enum_class,
        native_enum=False,
        length=length,
        values_callable=lambda e: [member.value for member in e],
        validate_strings=True,
    )


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.now(UTC),
    )
