from __future__ import annotations

from collections.abc import Iterable

import torch
from sentence_transformers import SentenceTransformer

from tender.config import Settings

EMBEDDING_MODEL_NAME = "sergeyzh/BERTA"
EMBEDDING_QUERY_PROMPT = "search_query: "
EMBEDDING_DOCUMENT_PROMPT = "search_document: "
EMBEDDING_DIM = 768


class SentenceTransformerEmbedder:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: SentenceTransformer | None = None
        self._device = self._detect_device()

    def _get_model(self) -> SentenceTransformer:
        if self._model is not None:
            return self._model
        backend, model_kwargs = self._runtime_config()
        self._model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=self._device,
            model_kwargs=model_kwargs,
            backend=backend,
        )
        return self._model

    def preload(self) -> None:
        self._get_model()

    def encode_queries(self, texts: Iterable[str]) -> list[list[float]]:
        return self._encode(texts, prompt=EMBEDDING_QUERY_PROMPT)

    def encode_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return self._encode(texts, prompt=EMBEDDING_DOCUMENT_PROMPT)

    def _encode(self, texts: Iterable[str], *, prompt: str | None = None) -> list[list[float]]:
        values = list(texts)
        if not values:
            return []
        model = self._get_model()
        embeddings = model.encode(
            values,
            batch_size=self._settings.index_batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            prompt=prompt,
        )
        return [embedding.tolist() for embedding in embeddings]

    def embedding_size(self) -> int:
        model = self._get_model()
        dimension = getattr(model, "get_sentence_embedding_dimension", None)
        if callable(dimension):
            return int(dimension())
        return EMBEDDING_DIM

    def _runtime_config(self) -> tuple[str, dict[str, object]]:
        if self._device == "cuda":
            return "torch", {"dtype": torch.float16}
        return "torch", {}

    @staticmethod
    def _detect_device() -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"
