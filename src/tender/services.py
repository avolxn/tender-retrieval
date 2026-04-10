from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from time import perf_counter

from tender.config import Settings
from tender.embeddings import SentenceTransformerEmbedder
from tender.models import SearchResult
from tender.opensearch_store import OpenSearchStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SearchTimings:
    query_embedding_ms: float
    opensearch_ms: float
    took_ms: float


@dataclass(slots=True)
class _PendingQuery:
    query: str
    future: asyncio.Future[list[float]]


class QueryEmbeddingBatcher:
    def __init__(self, *, settings: Settings, embedder: SentenceTransformerEmbedder) -> None:
        self._embedder = embedder
        self._max_batch_size = settings.query_batch_max_size
        self._wait_seconds = settings.query_batch_wait_ms / 1000
        self._pending: list[_PendingQuery] = []
        self._lock = asyncio.Lock()
        self._flush_task: asyncio.Task[None] | None = None
        self._closed = False

    async def encode(self, query: str) -> list[float]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[float]] = loop.create_future()
        should_flush = False
        async with self._lock:
            if self._closed:
                raise RuntimeError("query batcher is closed")
            self._pending.append(_PendingQuery(query=query, future=future))
            if len(self._pending) == 1:
                self._flush_task = asyncio.create_task(self._flush_after_delay())
            if len(self._pending) >= self._max_batch_size:
                should_flush = True
                if self._flush_task is not None:
                    self._flush_task.cancel()
                    self._flush_task = None
        if should_flush:
            await self._flush()
        return await future

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            flush_task = self._flush_task
            self._flush_task = None
        if flush_task is not None:
            flush_task.cancel()
            try:
                await flush_task
            except asyncio.CancelledError:
                pass
        await self._flush()

    async def _flush_after_delay(self) -> None:
        try:
            await asyncio.sleep(self._wait_seconds)
            await self._flush()
        except asyncio.CancelledError:
            pass

    async def _flush(self) -> None:
        async with self._lock:
            if not self._pending:
                return
            batch = self._pending
            self._pending = []
            self._flush_task = None

        try:
            embeddings = await asyncio.to_thread(
                self._embedder.encode_queries,
                [item.query for item in batch],
            )
            if len(embeddings) != len(batch):
                raise ValueError(f"Query embedding batch mismatch: {len(embeddings)} != {len(batch)}")
        except Exception as exc:
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)
            return

        for item, embedding in zip(batch, embeddings, strict=True):
            if not item.future.done():
                item.future.set_result(embedding)


class OpenSearchRetrievalService:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: SentenceTransformerEmbedder,
        store: OpenSearchStore,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._store = store
        self._query_batcher = QueryEmbeddingBatcher(settings=settings, embedder=embedder)

    async def preload(self) -> None:
        await asyncio.gather(
            asyncio.to_thread(self._embedder.preload),
            asyncio.to_thread(self._store.ensure_search_pipeline),
        )

    async def close(self) -> None:
        await self._query_batcher.close()

    async def search(self, query: str, *, categories: list[str] | None = None) -> tuple[list[SearchResult], SearchTimings]:
        total_start = perf_counter()
        embedding_start = perf_counter()
        vector = await self._query_batcher.encode(query)
        query_embedding_ms = (perf_counter() - embedding_start) * 1000

        opensearch_start = perf_counter()
        items = await asyncio.to_thread(
            self._store.search,
            self._store.INDEX_NAME,
            query,
            vector,
            categories=categories or [],
        )
        opensearch_ms = (perf_counter() - opensearch_start) * 1000
        timings = SearchTimings(
            query_embedding_ms=query_embedding_ms,
            opensearch_ms=opensearch_ms,
            took_ms=(perf_counter() - total_start) * 1000,
        )
        logger.info(
            "search timings took_ms=%.3f query_embedding_ms=%.3f opensearch_ms=%.3f items=%d categories=%d",
            timings.took_ms,
            timings.query_embedding_ms,
            timings.opensearch_ms,
            len(items),
            len(categories or []),
        )
        return items, timings

    async def healthcheck(self) -> bool:
        return await asyncio.to_thread(self._store.ping)

    @property
    def backend(self) -> str:
        return "opensearch"
