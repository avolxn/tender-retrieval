from __future__ import annotations

from typing import Any

from opensearchpy import OpenSearch, helpers

from tender.config import Settings
from tender.models import CanonicalProductDocument, SearchResult


class OpenSearchStore:
    INDEX_NAME = "catalog_search"
    SEARCH_PIPELINE_NAME = "catalog_hybrid_pipeline"
    VECTOR_FIELD = "embedding"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: OpenSearch | None = None

    def _get_client(self) -> OpenSearch:
        if self._client is not None:
            return self._client
        self._client = OpenSearch(hosts=[self._settings.opensearch_url])
        return self._client

    def ping(self) -> bool:
        return bool(self._get_client().ping())

    def ensure_search_pipeline(self) -> None:
        self._get_client().transport.perform_request(
            method="PUT",
            url=f"/_search/pipeline/{self.SEARCH_PIPELINE_NAME}",
            body={
                "description": "Hybrid search normalization pipeline",
                "phase_results_processors": [
                    {
                        "normalization-processor": {
                            "normalization": {"technique": "min_max"},
                            "combination": {
                                "technique": "arithmetic_mean",
                                "parameters": {
                                    "weights": [
                                        self._settings.opensearch_lexical_weight,
                                        self._settings.opensearch_semantic_weight,
                                    ]
                                },
                            },
                        }
                    }
                ],
            },
        )

    def create_index(self, name: str, vector_size: int, *, recreate: bool = False) -> None:
        client = self._get_client()
        self.ensure_search_pipeline()
        if client.indices.exists(index=name):
            if not recreate:
                return
            client.indices.delete(index=name)
        client.indices.create(index=name, body=self._index_definition(vector_size))

    def index_documents(
        self,
        name: str,
        documents: list[CanonicalProductDocument],
        embeddings: list[list[float]],
        *,
        refresh: bool = True,
    ) -> None:
        if not documents:
            return
        self.upsert_documents(name, documents, embeddings, refresh=refresh)

    def upsert_documents(
        self,
        name: str,
        documents: list[CanonicalProductDocument],
        embeddings: list[list[float]],
        *,
        refresh: bool,
    ) -> None:
        if not documents:
            return
        if len(documents) != len(embeddings):
            raise ValueError(
                f"OpenSearch bulk upsert input size mismatch: {len(documents)} documents, {len(embeddings)} embeddings"
            )
        success, errors = helpers.bulk(
            self._get_client(),
            (
                {
                    "_op_type": "index",
                    "_index": name,
                    "_id": document.item_id,
                    "_source": self._to_document(document, embedding),
                }
                for document, embedding in zip(documents, embeddings, strict=True)
            ),
        )
        if errors:
            raise RuntimeError(f"OpenSearch bulk indexing errors: {errors}")
        if success and refresh:
            self._get_client().indices.refresh(index=name)

    def delete_document(self, name: str, item_id: str, *, refresh: bool = True) -> None:
        client = self._get_client()
        if client.exists(index=name, id=item_id):
            client.delete(index=name, id=item_id, refresh=refresh)

    def refresh_index(self, name: str) -> None:
        self._get_client().indices.refresh(index=name)

    def search(
        self,
        name: str,
        query: str,
        vector: list[float],
        *,
        categories: list[str],
    ) -> list[SearchResult]:
        query_filter = self._category_filter(categories)
        lexical_filter = [query_filter] if query_filter is not None else []
        body = {
            "_source": {"excludes": [self.VECTOR_FIELD, "category_exact"]},
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "bool": {
                                "filter": lexical_filter,
                                "should": [
                                    {
                                        "match_phrase": {
                                            "name": {
                                                "query": query,
                                                "boost": 10.0,
                                            }
                                        }
                                    },
                                    {
                                        "match": {
                                            "name": {
                                                "query": query,
                                                "boost": 6.0,
                                                "prefix_length": 1,
                                            }
                                        }
                                    },
                                    {
                                        "match": {
                                            "category": {
                                                "query": query,
                                                "boost": 3.0,
                                            }
                                        }
                                    },
                                    {
                                        "match": {
                                            "attrs_text": {
                                                "query": query,
                                                "boost": 1.0,
                                            }
                                        }
                                    },
                                ],
                                "minimum_should_match": 1,
                            }
                        },
                        {
                            "knn": {
                                self.VECTOR_FIELD: {
                                    "vector": vector,
                                    "k": self._settings.semantic_candidates,
                                    **({"filter": query_filter} if query_filter is not None else {}),
                                }
                            }
                        },
                    ]
                }
            },
            "size": self._settings.result_size,
            "min_score": self._settings.opensearch_score_threshold,
        }
        response = self._get_client().transport.perform_request(
            method="POST",
            url=f"/{name}/_search",
            params={
                "search_pipeline": self.SEARCH_PIPELINE_NAME,
            },
            body=body,
        )
        return [
            SearchResult(
                item_id=hit["_id"],
                fused_score=float(hit.get("_score") or 0.0),
                payload=dict(hit.get("_source", {})),
            )
            for hit in response.get("hits", {}).get("hits", [])
        ]

    def _to_document(self, document: CanonicalProductDocument, embedding: list[float]) -> dict[str, Any]:
        return {
            "item_id": document.item_id,
            "name": document.name,
            "category": document.category,
            "category_exact": document.category_exact,
            "attrs_text": document.attrs_text,
            self.VECTOR_FIELD: embedding,
        }

    def _index_definition(self, vector_size: int) -> dict[str, Any]:
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": self._settings.opensearch_shards,
                    "number_of_replicas": self._settings.opensearch_replicas,
                },
                "analysis": self._analysis_settings(),
            },
            "mappings": {
                "properties": {
                    "item_id": {"type": "keyword"},
                    "name": self._text_field_mapping(),
                    "category": self._text_field_mapping(),
                    "category_exact": {"type": "keyword", "normalizer": "lower_keyword"},
                    "attrs_text": self._text_field_mapping(),
                    self.VECTOR_FIELD: {
                        "type": "knn_vector",
                        "dimension": vector_size,
                        "method": {
                            "name": "hnsw",
                            "engine": "lucene",
                            "space_type": "cosinesimil",
                        },
                    },
                }
            },
        }

    @staticmethod
    def _category_filter(categories: list[str]) -> dict[str, Any] | None:
        if not categories:
            return None
        return {"terms": {"category_exact": [cat.lower() for cat in categories]}}

    def _analysis_settings(self) -> dict[str, Any]:
        return {
            "filter": {
                "ru_stop": {
                    "type": "stop",
                    "stopwords": "_russian_",
                },
                "ru_stemmer": {
                    "type": "stemmer",
                    "language": "russian",
                },
            },
            "analyzer": {
                "ru_text": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "ru_stop", "ru_stemmer"],
                },
            },
            "normalizer": {
                "lower_keyword": {
                    "type": "custom",
                    "filter": ["lowercase"],
                }
            },
        }

    @staticmethod
    def _text_field_mapping() -> dict[str, Any]:
        return {
            "type": "text",
            "analyzer": "ru_text",
        }
