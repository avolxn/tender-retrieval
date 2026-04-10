from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException

from tender.config import Settings, get_settings
from tender.embeddings import SentenceTransformerEmbedder
from tender.jobs import IndexCoordinator, RebuildJobNotFoundError, RebuildJobRegistry
from tender.opensearch_store import OpenSearchStore
from tender.schemas import (
    AcceptedResponse,
    DeleteRequest,
    HealthResponse,
    RebuildAcceptedResponse,
    RebuildRequest,
    RebuildStatusResponse,
    SearchRequest,
    SearchResponse,
    SearchResponseItem,
    SearchResponseTimings,
    UpsertRequest,
)
from tender.services import OpenSearchRetrievalService
from tender.text import RussianTextNormalizer

logger = logging.getLogger(__name__)


def _log_background_task_result(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exception = task.exception()
    if exception is not None:
        logger.error("indexing task failed: %s", exception)


def fire_and_forget(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    task.add_done_callback(_log_background_task_result)
    return task


class AppContainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        normalizer = RussianTextNormalizer()
        embedder = SentenceTransformerEmbedder(settings)
        store = OpenSearchStore(settings)
        self.rebuild_jobs = RebuildJobRegistry()
        self.coordinator = IndexCoordinator(
            settings=settings,
            normalizer=normalizer,
            embedder=embedder,
            store=store,
        )
        self.search_service = OpenSearchRetrievalService(
            settings=settings,
            embedder=embedder,
            store=store,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    container = AppContainer(settings)
    await container.search_service.preload()
    app.state.container = container
    try:
        yield
    finally:
        await container.search_service.close()


app = FastAPI(title="Tender Retrieval API", lifespan=lifespan)


def get_container() -> AppContainer:
    return app.state.container


@app.get("/health", response_model=HealthResponse)
async def health(container: AppContainer = Depends(get_container)) -> HealthResponse:
    opensearch_ok = await container.search_service.healthcheck()
    return HealthResponse(
        status="ok" if opensearch_ok else "degraded",
        backend=container.search_service.backend,
        opensearch=opensearch_ok,
    )


@app.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    container: AppContainer = Depends(get_container),
) -> SearchResponse:
    items, timings = await container.search_service.search(
        request.query,
        categories=request.categories,
    )
    return SearchResponse(
        query=request.query,
        took_ms=timings.took_ms,
        timings=SearchResponseTimings(
            query_embedding_ms=timings.query_embedding_ms,
            opensearch_ms=timings.opensearch_ms,
        ),
        items=[
            SearchResponseItem(
                item_id=item.item_id,
                fused_score=item.fused_score,
                payload=item.payload,
            )
            for item in items
        ],
    )


@app.post("/index/upsert", response_model=AcceptedResponse)
async def upsert(
    request: UpsertRequest,
    container: AppContainer = Depends(get_container),
) -> AcceptedResponse:
    records = [record.to_record() for record in request.records]
    fire_and_forget(container.coordinator.upsert(records))
    return AcceptedResponse()


@app.post("/index/delete", response_model=AcceptedResponse)
async def delete(
    request: DeleteRequest,
    container: AppContainer = Depends(get_container),
) -> AcceptedResponse:
    fire_and_forget(container.coordinator.delete(request.item_ids))
    return AcceptedResponse()


@app.post("/index/rebuild", response_model=RebuildAcceptedResponse)
async def rebuild(
    request: RebuildRequest,
    container: AppContainer = Depends(get_container),
) -> RebuildAcceptedResponse:
    catalog_path = Path(request.catalog_path) if request.catalog_path else container.settings.catalog_path
    artifact_path = Path(request.artifact_path) if request.artifact_path else None
    job = container.rebuild_jobs.create_job(
        catalog_path=catalog_path,
        artifact_path=artifact_path,
    )
    fire_and_forget(
        container.coordinator.rebuild(
            catalog_path=catalog_path,
            artifact_path=artifact_path,
            progress=container.rebuild_jobs.get_handle(job.job_id),
        )
    )
    return RebuildAcceptedResponse(job_id=job.job_id)


@app.get("/index/rebuild/{job_id}", response_model=RebuildStatusResponse)
async def rebuild_status(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> RebuildStatusResponse:
    try:
        job = container.rebuild_jobs.get_job(job_id)
    except RebuildJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"rebuild job not found: {job_id}") from exc
    return RebuildStatusResponse(
        job_id=job.job_id,
        status=job.status,
        catalog_path=job.catalog_path,
        artifact_path=job.artifact_path,
        processed_records=job.processed_records,
        total_records=job.total_records,
        progress=job.progress,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def run() -> None:
    settings = get_settings()
    uvicorn.run("tender.api:app", host=settings.host, port=settings.port, reload=False)
