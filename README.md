# TenderHack 2026 · Track: Personalized Search

**Metrics: nDCG@10 / MRR@10 / HitRate@5 · Backend: OpenSearch Hybrid**

---

## Solution overview

This project implements a production-style hybrid retrieval service for a large procurement catalog.
Each `/search` request combines lexical and semantic retrieval in a single native OpenSearch hybrid query.

**Architecture:**

1. **Single-index storage** — one OpenSearch index stores both text fields and dense vectors:
   - lexical fields: `name`, `category`, `attrs_text`
   - filtering field: `category_exact` (`keyword`)
   - semantic field: `embedding` (`knn_vector`)

2. **Hybrid retrieval pipeline** — one request executes:
   - lexical branch (`match_phrase` + boosted `match`)
   - semantic branch (`knn` over `embedding`)
   - score normalization and weighted fusion through OpenSearch search pipeline (`min_max` + `arithmetic_mean`)

3. **Embedding inference** — `sentence-transformers` model `sergeyzh/BERTA`:
   - query/document prompts: `search_query:` and `search_document:`
   - startup preload to reduce first-request latency
   - micro-batching for concurrent query embedding inference

4. **Indexing modes**:
   - online rebuild from CSV catalog
   - incremental upsert/delete
   - offline artifact-driven rebuild (precomputed dense embeddings)

---

## Requirements

|Requirement|Value|
|---|---|
|Python|`>=3.12`|
|Runtime dependencies|`FastAPI`, `OpenSearch`, `sentence-transformers`, `uvicorn`, `numpy`|
|OpenSearch|Local Docker (`docker compose`)|
|Main data files|`data/catalog_items.csv`, `data/contracts.csv`|

---

## Quick start

### 1. Start OpenSearch

```bash
docker compose up -d opensearch
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Run API

```bash
uv run tender-api
```

### 4. Build index

```bash
curl -X POST http://127.0.0.1:8000/index/rebuild \
  -H 'Content-Type: application/json' \
  -d '{}'
```

### 5. Evaluate retrieval quality

```bash
uv run python scripts/evaluate_retrieval.py \
  --split test \
  --concurrency 8
```

The script writes run artifacts to `artifacts/experiments/<timestamp>/`:

- `metrics_test.json`
- `metrics_test_per_query.jsonl`

---

## Repository structure

```text
.
├── README.md
├── pyproject.toml
├── docker-compose.yml
│
├── artifacts/
│   └── experiments/                 # timestamped retrieval runs
│
├── data/
│   ├── catalog_items.csv
│   ├── contracts.csv
│   ├── retrieval_eval/
│   │   ├── queries.tsv
│   │   ├── qrels.tsv
│   │   └── stats.json
│   └── semantic_catalog/            # offline embedding artifacts
│
├── scripts/
│   ├── build_dense_embeddings.py
│   ├── build_retrieval_eval_dataset.py
│   ├── evaluate_retrieval.py
│   └── compare_retrieval_runs.py
│
└── src/
    └── tender/
        ├── api.py
        ├── services.py
        ├── opensearch_store.py
        ├── jobs.py
        ├── embeddings.py
        ├── artifacts.py
        ├── text.py
        └── schemas.py
```

---

## Data provenance

Retrieval evaluation data is generated from internal tender data files:

- source contracts: `data/contracts.csv`
- source catalog: `data/catalog_items.csv`

Generation pipeline (`scripts/build_retrieval_eval_dataset.py`) creates:

- `data/retrieval_eval/queries.tsv`
- `data/retrieval_eval/qrels.tsv`
- `data/retrieval_eval/stats.json`

Current dataset stats (`data/retrieval_eval/stats.json`):

- catalog items: **537,314**
- total contracts: **2,010,224**
- selected queries: **17,815**
- split sizes: **14,300 eval** / **3,515 test**

---

## Performance (from artifacts)

Metrics below are taken from `artifacts/experiments/*/metrics_test.json`.

|Run|Evaluated queries|nDCG@10|MRR@10|HitRate@5|QPS|p95 pipeline ms|
|---|---|---|---|---|---|---|
|`20260404T150610Z`|3,515|0.5459|0.5119|0.6125|5.950|11,167|
|`20260404T162105Z`|1,500|0.6096|0.5761|0.6753|**6.924**|2,425|
|`20260404T163101Z`|1,500|0.6126|0.5806|0.6787|5.654|3,277|
|`20260404T164318Z`|1,500|0.6099|0.5766|0.6760|6.720|2,635|
|`20260404T170224Z`|1,500|0.4924|0.4478|0.5567|6.571|2,682|
|`20260404T170936Z`|1,500|0.6125|0.5800|0.6793|6.310|2,694|
|`20260404T172652Z`|1,500|0.5745|0.5477|0.6300|6.060|3,161|
|`20260404T173608Z`|1,500|0.6126|0.5806|0.6787|6.568|2,762|
|`20260404T174352Z`|1,500|0.6126|0.5806|0.6787|6.691|2,638|
|**`20260404T191823Z`**|**1,500**|**0.6134**|**0.5811**|**0.6820**|3.090|6,673|

**Best quality run:** `20260404T191823Z` (highest nDCG@10 / MRR@10 / HitRate@5).
**Best throughput run:** `20260404T162105Z` (highest QPS, much lower p95 latency).

---

## Search pipeline details

Each search request returns:

- `took_ms`
- `timings.query_embedding_ms`
- `timings.opensearch_ms`
- `fused_score`
- item `payload`

Main controls:

- `TENDER_SEMANTIC_CANDIDATES`
- `TENDER_RESULT_SIZE`
- `TENDER_OPENSEARCH_SCORE_THRESHOLD`
- `TENDER_OPENSEARCH_LEXICAL_WEIGHT`
- `TENDER_OPENSEARCH_SEMANTIC_WEIGHT`

---

## Offline artifacts

Use offline artifacts when embeddings are precomputed on a separate machine:

```bash
uv run python scripts/build_dense_embeddings.py \
  --catalog-path data/catalog_items.csv \
  --output-dir data/semantic_catalog
```

Then rebuild from artifact:

```bash
curl -X POST http://127.0.0.1:8000/index/rebuild \
  -H 'Content-Type: application/json' \
  -d '{"catalog_path":"data/catalog_items.csv","artifact_path":"data/semantic_catalog"}'
```

Artifact handling:

- writer: `src/tender/artifacts.py`
- consumer: `src/tender/jobs.py`

---

## API

|Method|Path|Description|
|---|---|---|
|`GET`|`/health`|OpenSearch connectivity check|
|`POST`|`/search`|Native OpenSearch hybrid search|
|`POST`|`/index/rebuild`|Full index rebuild from catalog or artifact|
|`GET`|`/index/rebuild/{job_id}`|Rebuild status and progress|
|`POST`|`/index/upsert`|Upsert catalog items|
|`POST`|`/index/delete`|Delete items by `item_id`|

---

## Environment variables

Core:

|Variable|Default|Description|
|---|---|---|
|`TENDER_HOST`|`0.0.0.0`|API host|
|`TENDER_PORT`|`8000`|API port|
|`TENDER_CATALOG_PATH`|`data/catalog_items.csv`|Default catalog path|
|`TENDER_OPENSEARCH_URL`|`http://localhost:9200`|OpenSearch URL|
|`TENDER_OPENSEARCH_SHARDS`|`1`|Index shard count|
|`TENDER_OPENSEARCH_REPLICAS`|`0`|Index replica count|

Search:

|Variable|Default|Description|
|---|---|---|
|`TENDER_SEMANTIC_CANDIDATES`|`100`|`k` for semantic branch|
|`TENDER_RESULT_SIZE`|`1000`|Final result size|
|`TENDER_OPENSEARCH_SCORE_THRESHOLD`|`0.0`|Minimum fused score|
|`TENDER_OPENSEARCH_LEXICAL_WEIGHT`|`0.6`|Lexical branch weight|
|`TENDER_OPENSEARCH_SEMANTIC_WEIGHT`|`0.4`|Semantic branch weight|

Embeddings and batching:

|Variable|Default|Description|
|---|---|---|
|`TENDER_INDEX_BATCH_SIZE`|`64`|Document embedding batch size for indexing|
|`TENDER_QUERY_BATCH_MAX_SIZE`|`8`|Max query micro-batch size|
|`TENDER_QUERY_BATCH_WAIT_MS`|`10`|Max wait before flushing partial query batch|
|`TENDER_BULK_BATCH_SIZE`|`128`|Bulk indexing batch size|

---

## Current limitations

- Background indexing jobs run in the same API process.
- Rebuild job state is in-memory only (non-persistent).
- No auth layer yet.
- No dedicated observability stack (metrics/tracing) yet.
- No reranker stage after hybrid retrieval.
