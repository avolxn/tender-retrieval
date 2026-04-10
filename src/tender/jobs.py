from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from tender.artifacts import open_rebuild_artifact
from tender.config import Settings
from tender.embeddings import SentenceTransformerEmbedder
from tender.models import CanonicalProductDocument, CatalogRecord
from tender.opensearch_store import OpenSearchStore
from tender.parsing import load_deduplicated_catalog_records
from tender.text import RussianTextNormalizer


def _utcnow() -> datetime:
    return datetime.now(UTC)


class RebuildJobNotFoundError(KeyError):
    pass


@dataclass(slots=True)
class RebuildJobSnapshot:
    job_id: str
    status: str
    catalog_path: str | None = None
    artifact_path: str | None = None
    processed_records: int = 0
    total_records: int | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def progress(self) -> float:
        if self.status == "completed":
            return 1.0
        if not self.total_records:
            return 0.0
        return min(self.processed_records / self.total_records, 1.0)


class RebuildJobHandle:
    def __init__(self, registry: RebuildJobRegistry, job_id: str) -> None:
        self._registry = registry
        self._job_id = job_id

    def start(self, *, total_records: int) -> None:
        self._registry._update(
            self._job_id,
            lambda state: self._start_state(state, total_records),
        )

    def advance(self, processed_delta: int) -> None:
        self._registry._update(
            self._job_id,
            lambda state: self._advance_state(state, processed_delta),
        )

    def complete(self) -> None:
        self._registry._update(self._job_id, self._complete_state)

    def fail(self, error: str) -> None:
        self._registry._update(
            self._job_id,
            lambda state: self._fail_state(state, error),
        )

    @staticmethod
    def _start_state(state: RebuildJobSnapshot, total_records: int) -> None:
        state.status = "running"
        state.total_records = total_records
        state.started_at = _utcnow()

    @staticmethod
    def _advance_state(state: RebuildJobSnapshot, processed_delta: int) -> None:
        state.processed_records += processed_delta

    @staticmethod
    def _complete_state(state: RebuildJobSnapshot) -> None:
        state.status = "completed"
        if state.total_records is not None:
            state.processed_records = state.total_records
        state.finished_at = _utcnow()

    @staticmethod
    def _fail_state(state: RebuildJobSnapshot, error: str) -> None:
        state.status = "failed"
        state.error = error
        state.finished_at = _utcnow()


class RebuildJobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, RebuildJobSnapshot] = {}
        self._lock = Lock()

    def create_job(
        self,
        *,
        catalog_path: Path | None = None,
        artifact_path: Path | None = None,
    ) -> RebuildJobSnapshot:
        snapshot = RebuildJobSnapshot(
            job_id=uuid4().hex,
            status="queued",
            catalog_path=str(catalog_path) if catalog_path is not None else None,
            artifact_path=str(artifact_path) if artifact_path is not None else None,
        )
        with self._lock:
            self._jobs[snapshot.job_id] = snapshot
        return replace(snapshot)

    def get_job(self, job_id: str) -> RebuildJobSnapshot:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            if snapshot is None:
                raise RebuildJobNotFoundError(job_id)
            return replace(snapshot)

    def get_handle(self, job_id: str) -> RebuildJobHandle:
        self.get_job(job_id)
        return RebuildJobHandle(self, job_id)

    def _update(self, job_id: str, update_fn) -> None:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            if snapshot is None:
                raise RebuildJobNotFoundError(job_id)
            update_fn(snapshot)


class IndexCoordinator:
    def __init__(
        self,
        *,
        settings: Settings,
        normalizer: RussianTextNormalizer,
        embedder: SentenceTransformerEmbedder,
        store: OpenSearchStore,
    ) -> None:
        self._settings = settings
        self._normalizer = normalizer
        self._embedder = embedder
        self._store = store

    async def rebuild(
        self,
        catalog_path: Path | None = None,
        artifact_path: Path | None = None,
        *,
        progress: RebuildJobHandle | None = None,
    ) -> None:
        try:
            if artifact_path is not None:
                resolved_catalog_path = catalog_path or self._settings.catalog_path
                await asyncio.to_thread(
                    self._rebuild_with_artifact_sync,
                    resolved_catalog_path,
                    artifact_path,
                    progress,
                )
            else:
                resolved_path = catalog_path or self._settings.catalog_path
                await asyncio.to_thread(self._rebuild_sync, resolved_path, progress)
        except Exception as exc:
            if progress is not None:
                progress.fail(str(exc))
            raise
        else:
            if progress is not None:
                progress.complete()

    async def upsert(self, records: list[CatalogRecord]) -> None:
        await asyncio.to_thread(self._upsert_sync, records)

    async def delete(self, item_ids: list[str]) -> None:
        await asyncio.to_thread(self._delete_sync, item_ids)

    def _rebuild_sync(self, catalog_path: Path, progress: RebuildJobHandle | None = None) -> None:
        index_name = self._store.INDEX_NAME
        records = load_deduplicated_catalog_records(catalog_path)
        if progress is not None:
            progress.start(total_records=len(records))

        self._store.create_index(
            index_name,
            self._embedder.embedding_size(),
            recreate=True,
        )

        batch: list[CanonicalProductDocument] = []
        for record in records:
            batch.append(self._normalizer.build_document(record))
            if len(batch) >= self._settings.bulk_batch_size:
                self._index_batch(index_name, batch)
                if progress is not None:
                    progress.advance(len(batch))
                batch.clear()
        if batch:
            self._index_batch(index_name, batch)
            if progress is not None:
                progress.advance(len(batch))
        self._store.refresh_index(index_name)

    def _rebuild_with_artifact_sync(
        self,
        catalog_path: Path,
        artifact_path: Path,
        progress: RebuildJobHandle | None = None,
    ) -> None:
        index_name = self._store.INDEX_NAME
        records = load_deduplicated_catalog_records(catalog_path)
        manifest, batches = open_rebuild_artifact(
            artifact_path,
            batch_size=self._settings.bulk_batch_size,
        )
        if manifest.records_count != len(records):
            raise ValueError(
                f"Artifact record count mismatch: {manifest.records_count}, expected {len(records)} from catalog"
            )
        if progress is not None:
            progress.start(total_records=manifest.records_count)

        self._store.create_index(
            index_name,
            manifest.embedding_dim,
            recreate=True,
        )

        indexed_records = 0
        for artifact_documents, embeddings in batches:
            batch_records = records[indexed_records : indexed_records + len(artifact_documents)]
            documents = [self._normalizer.build_document(record) for record in batch_records]
            actual_ids = [document.item_id for document in documents]
            expected_ids = [document.item_id for document in artifact_documents]
            if actual_ids != expected_ids:
                raise ValueError("Artifact item_id order mismatch against catalog rebuild input")
            self._index_batch_with_embeddings(index_name, documents, embeddings)
            if progress is not None:
                progress.advance(len(documents))
            indexed_records += len(documents)
        if indexed_records != len(records):
            raise ValueError(f"Artifact batch count mismatch: indexed {indexed_records}, expected {len(records)}")
        self._store.refresh_index(index_name)

    def _upsert_sync(self, records: list[CatalogRecord]) -> None:
        documents = [self._normalizer.build_document(record) for record in records]
        embeddings = self._embedder.encode_documents(document.semantic_text for document in documents)
        self._store.upsert_documents(self._store.INDEX_NAME, documents, embeddings)

    def _delete_sync(self, item_ids: list[str]) -> None:
        for item_id in item_ids:
            self._store.delete_document(self._store.INDEX_NAME, item_id, refresh=False)
        if item_ids:
            self._store.refresh_index(self._store.INDEX_NAME)

    def _index_batch(
        self,
        index_name: str,
        documents: list[CanonicalProductDocument],
    ) -> None:
        embeddings = self._embedder.encode_documents(document.semantic_text for document in documents)
        self._index_batch_with_embeddings(index_name, documents, embeddings)

    def _index_batch_with_embeddings(
        self,
        index_name: str,
        documents: list[CanonicalProductDocument],
        embeddings: list[list[float]],
    ) -> None:
        self._store.index_documents(index_name, documents, embeddings, refresh=False)
