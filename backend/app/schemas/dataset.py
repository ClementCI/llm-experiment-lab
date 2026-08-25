import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DatasetItemIn(BaseModel):
    input: str = Field(min_length=1)
    expected_output: Any
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(default="v1", max_length=50)
    description: str | None = Field(default=None, max_length=1000)
    items: list[DatasetItemIn] = Field(min_length=1)


class DatasetItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    input: str
    expected_output: Any
    item_metadata: dict[str, Any]


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    version: str
    description: str | None
    created_at: datetime
    items: list[DatasetItemOut] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    version: str
    created_at: datetime
