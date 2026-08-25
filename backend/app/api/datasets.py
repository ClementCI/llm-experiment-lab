import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.models.dataset import Dataset, DatasetItem
from app.schemas.dataset import DatasetCreate, DatasetItemIn, DatasetOut, DatasetSummary

router = APIRouter(prefix="/datasets", tags=["datasets"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.post("", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
async def create_dataset(
    payload: DatasetCreate, session: AsyncSession = Depends(get_session)
) -> Dataset:
    dataset = Dataset(name=payload.name, version=payload.version, description=payload.description)
    dataset.items = [
        DatasetItem(
            input=item.input,
            expected_output=item.expected_output,
            item_metadata=item.metadata,
        )
        for item in payload.items
    ]
    session.add(dataset)
    await session.commit()
    await session.refresh(dataset)
    return dataset


@router.post("/upload", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile,
    name: str,
    version: str = "v1",
    session: AsyncSession = Depends(get_session),
) -> Dataset:
    """Ingest a JSONL file where each line is {input, expected_output, metadata?}."""
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"dataset exceeds {MAX_UPLOAD_BYTES} bytes",
        )

    items: list[DatasetItemIn] = []
    for lineno, line in enumerate(content.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"line {lineno}: invalid JSON ({exc.msg})"
            ) from exc
        try:
            items.append(
                DatasetItemIn(
                    input=record["input"],
                    expected_output=record["expected_output"],
                    metadata=record.get("metadata", {}),
                )
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"line {lineno}: {exc}"
            ) from exc

    if not items:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "dataset contains no items")

    return await create_dataset(DatasetCreate(name=name, version=version, items=items), session)


@router.get("", response_model=list[DatasetSummary])
async def list_datasets(session: AsyncSession = Depends(get_session)) -> list[Dataset]:
    result = await session.execute(select(Dataset).order_by(Dataset.created_at.desc()))
    return list(result.scalars().all())


@router.get("/{dataset_id}", response_model=DatasetOut)
async def get_dataset(
    dataset_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> Dataset:
    dataset = await session.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "dataset not found")
    return dataset
