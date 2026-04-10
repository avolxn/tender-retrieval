from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from tender.models import CatalogRecord


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    categories: list[str] = Field(default_factory=list)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class SearchResponseItem(BaseModel):
    item_id: str
    fused_score: float
    payload: dict = Field(default_factory=dict)


class SearchResponseTimings(BaseModel):
    query_embedding_ms: float
    opensearch_ms: float


class SearchResponse(BaseModel):
    query: str
    took_ms: float
    timings: SearchResponseTimings
    items: list[SearchResponseItem]


class CatalogRecordPayload(BaseModel):
    item_id: str
    name: str
    category: str
    attrs_blob: str

    def to_record(self) -> CatalogRecord:
        return CatalogRecord(
            item_id=self.item_id,
            name=self.name,
            category=self.category,
            attrs_blob=self.attrs_blob,
        )


class UpsertRequest(BaseModel):
    records: list[CatalogRecordPayload]


class DeleteRequest(BaseModel):
    item_ids: list[str] = Field(min_length=1)


class RebuildRequest(BaseModel):
    catalog_path: str | None = None
    artifact_path: str | None = None


class AcceptedResponse(BaseModel):
    status: str = "accepted"


class RebuildAcceptedResponse(AcceptedResponse):
    job_id: str


class RebuildStatusResponse(BaseModel):
    job_id: str
    status: str
    catalog_path: str | None = None
    artifact_path: str | None = None
    processed_records: int
    total_records: int | None = None
    progress: float
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class HealthResponse(BaseModel):
    status: str
    backend: str
    opensearch: bool
