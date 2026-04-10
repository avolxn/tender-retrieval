from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value is not None else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value is not None else default


@dataclass(slots=True)
class Settings:
    host: str = field(default_factory=lambda: _env("TENDER_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("TENDER_PORT", 8000))

    catalog_path: Path = field(default_factory=lambda: Path(_env("TENDER_CATALOG_PATH", "data/catalog_items.csv")))

    opensearch_url: str = field(default_factory=lambda: _env("TENDER_OPENSEARCH_URL", "http://localhost:9200"))
    opensearch_shards: int = field(default_factory=lambda: _env_int("TENDER_OPENSEARCH_SHARDS", 1))
    opensearch_replicas: int = field(default_factory=lambda: _env_int("TENDER_OPENSEARCH_REPLICAS", 0))

    semantic_candidates: int = field(default_factory=lambda: _env_int("TENDER_SEMANTIC_CANDIDATES", 100))
    result_size: int = field(default_factory=lambda: _env_int("TENDER_RESULT_SIZE", 100))
    opensearch_score_threshold: float = field(
        default_factory=lambda: _env_float("TENDER_OPENSEARCH_SCORE_THRESHOLD", 0.0)
    )

    index_batch_size: int = field(default_factory=lambda: _env_int("TENDER_INDEX_BATCH_SIZE", 64))
    query_batch_max_size: int = field(default_factory=lambda: _env_int("TENDER_QUERY_BATCH_MAX_SIZE", 8))
    query_batch_wait_ms: int = field(default_factory=lambda: _env_int("TENDER_QUERY_BATCH_WAIT_MS", 10))

    opensearch_lexical_weight: float = field(
        default_factory=lambda: _env_float("TENDER_OPENSEARCH_LEXICAL_WEIGHT", 0.6)
    )
    opensearch_semantic_weight: float = field(
        default_factory=lambda: _env_float("TENDER_OPENSEARCH_SEMANTIC_WEIGHT", 0.4)
    )

    bulk_batch_size: int = field(default_factory=lambda: _env_int("TENDER_BULK_BATCH_SIZE", 2048))

    def __post_init__(self) -> None:
        if self.semantic_candidates <= 0:
            raise ValueError("TENDER_SEMANTIC_CANDIDATES must be greater than 0")
        if self.result_size <= 0:
            raise ValueError("TENDER_RESULT_SIZE must be greater than 0")
        if self.opensearch_score_threshold < 0:
            raise ValueError("TENDER_OPENSEARCH_SCORE_THRESHOLD must be greater than or equal to 0")
        if self.query_batch_max_size <= 0:
            raise ValueError("TENDER_QUERY_BATCH_MAX_SIZE must be greater than 0")
        if self.query_batch_wait_ms < 0:
            raise ValueError("TENDER_QUERY_BATCH_WAIT_MS must be greater than or equal to 0")


def get_settings() -> Settings:
    return Settings()
