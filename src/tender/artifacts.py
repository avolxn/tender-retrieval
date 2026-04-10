from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from tender.config import Settings
from tender.embeddings import EMBEDDING_MODEL_NAME, SentenceTransformerEmbedder
from tender.models import CanonicalProductDocument
from tender.parsing import load_deduplicated_catalog_records
from tender.text import RussianTextNormalizer

ARTIFACT_MANIFEST = "manifest.json"
ARTIFACT_DOCUMENTS = "documents.jsonl"
ARTIFACT_EMBEDDINGS = "embeddings.npy"


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class RebuildArtifactManifest:
    version: int
    created_at: str
    catalog_path: str
    records_count: int
    embedding_dim: int
    embedding_model_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RebuildArtifactManifest:
        return cls(
            version=int(value["version"]),
            created_at=str(value["created_at"]),
            catalog_path=str(value["catalog_path"]),
            records_count=int(value["records_count"]),
            embedding_dim=int(value["embedding_dim"]),
            embedding_model_name=str(value["embedding_model_name"]),
        )


def write_rebuild_artifact(
    *,
    settings: Settings,
    catalog_path: Path,
    output_dir: Path,
) -> RebuildArtifactManifest:
    records = load_deduplicated_catalog_records(catalog_path)
    normalizer = RussianTextNormalizer()
    embedder = SentenceTransformerEmbedder(settings)

    output_dir.mkdir(parents=True, exist_ok=True)
    documents_path = output_dir / ARTIFACT_DOCUMENTS
    embeddings_path = output_dir / ARTIFACT_EMBEDDINGS
    manifest_path = output_dir / ARTIFACT_MANIFEST

    embedding_dim = embedder.embedding_size()
    embeddings = open_memmap(
        embeddings_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(records), embedding_dim),
    )
    offset = 0
    batch_starts = range(0, len(records), settings.bulk_batch_size)
    with (
        documents_path.open("w", encoding="utf-8") as handle,
        tqdm(
            total=len(records),
            desc="Building dense embeddings",
            unit="item",
            unit_scale=True,
        ) as progress,
    ):
        for start in batch_starts:
            batch_records = records[start : start + settings.bulk_batch_size]
            documents = [normalizer.build_document(record) for record in batch_records]
            batch_embeddings = np.asarray(
                embedder.encode_documents(document.semantic_text for document in documents),
                dtype=np.float32,
            )
            if batch_embeddings.shape != (len(documents), embedding_dim):
                raise ValueError(
                    f"Unexpected embedding matrix shape: {batch_embeddings.shape}, expected {(len(documents), embedding_dim)}"
                )
            embeddings[offset : offset + len(documents)] = batch_embeddings
            offset += len(documents)
            for document in documents:
                handle.write(json.dumps(asdict(document), ensure_ascii=False))
                handle.write("\n")
            progress.update(len(batch_records))
    del embeddings

    manifest = RebuildArtifactManifest(
        version=1,
        created_at=_utcnow_iso(),
        catalog_path=str(catalog_path),
        records_count=len(records),
        embedding_dim=embedding_dim,
        embedding_model_name=EMBEDDING_MODEL_NAME,
    )
    manifest_path.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def load_rebuild_artifact_manifest(artifact_dir: Path) -> RebuildArtifactManifest:
    manifest_path = artifact_dir / ARTIFACT_MANIFEST
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = RebuildArtifactManifest.from_dict(payload)
    if manifest.version != 1:
        raise ValueError(f"Unsupported artifact version: {manifest.version}, expected 1")
    return manifest


def open_rebuild_artifact(
    artifact_dir: Path,
    *,
    batch_size: int,
) -> tuple[
    RebuildArtifactManifest,
    Iterator[tuple[list[CanonicalProductDocument], list[list[float]]]],
]:
    manifest = load_rebuild_artifact_manifest(artifact_dir)
    documents_path = artifact_dir / ARTIFACT_DOCUMENTS
    embeddings_path = artifact_dir / ARTIFACT_EMBEDDINGS
    embedding_matrix = np.load(embeddings_path, mmap_mode="r")
    if embedding_matrix.shape != (manifest.records_count, manifest.embedding_dim):
        raise ValueError(
            f"Artifact embeddings shape mismatch: {embedding_matrix.shape}, expected {(manifest.records_count, manifest.embedding_dim)}"
        )

    def iterator() -> Iterator[tuple[list[CanonicalProductDocument], list[list[float]]]]:
        current_documents: list[CanonicalProductDocument] = []
        start_index = 0
        with documents_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                current_documents.append(CanonicalProductDocument(**payload))
                if len(current_documents) >= batch_size:
                    embeddings = embedding_matrix[start_index : start_index + len(current_documents)]
                    yield current_documents, embeddings.tolist()
                    start_index += len(current_documents)
                    current_documents = []
        if current_documents:
            embeddings = embedding_matrix[start_index : start_index + len(current_documents)]
            yield current_documents, embeddings.tolist()
            start_index += len(current_documents)
        if start_index != manifest.records_count:
            raise ValueError(f"Artifact documents count mismatch: {start_index}, expected {manifest.records_count}")

    return manifest, iterator()
