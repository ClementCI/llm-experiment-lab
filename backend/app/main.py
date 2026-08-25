import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import datasets, experiments
from app.core.config import get_settings
from app.core.exceptions import LabError

settings = get_settings()
logging.basicConfig(level=settings.log_level)

app = FastAPI(
    title="LLM Experiment Lab",
    description="Benchmark and optimize LLM applications across models, prompts, and providers.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets.router)
app.include_router(experiments.router)


@app.exception_handler(LabError)
async def lab_error_handler(_request, exc: LabError):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/health", tags=["meta"])
async def health() -> dict[str, str]:
    return {"status": "ok"}
