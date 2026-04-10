#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from tqdm import tqdm

from tender.config import get_settings
from tender.embeddings import SentenceTransformerEmbedder
from tender.opensearch_store import OpenSearchStore
from tender.services import OpenSearchRetrievalService

EXPERIMENTS_ROOT = Path("artifacts/experiments")


@dataclass(slots=True)
class QueryRow:
    query_id: str
    query: str
    split: str


@dataclass(slots=True)
class EvalSample:
    query_id: str
    query: str
    pipeline_ms: float
    retrieved_doc_ids: list[str]
    relevant_docs: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality against queries.tsv and qrels.tsv")
    parser.add_argument(
        "--queries-path",
        default="data/retrieval_eval/queries.tsv",
        help="Path to queries.tsv",
    )
    parser.add_argument(
        "--qrels-path",
        default="data/retrieval_eval/qrels.tsv",
        help="Path to qrels.tsv",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["eval", "test", "all"],
        help="Which split to evaluate",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of queries to evaluate (0 means no limit)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of concurrent direct retrieval calls during evaluation.",
    )
    parser.add_argument(
        "--pause-ms",
        type=float,
        default=0.0,
        help="Optional sleep between requests in milliseconds",
    )
    parser.add_argument(
        "--show-failures",
        type=int,
        default=10,
        help="How many failed queries to print",
    )
    parser.add_argument(
        "--output-json",
        help="Path to write the summary JSON. If omitted, a timestamped file is created automatically.",
    )
    parser.add_argument(
        "--experiment-name",
        help="Experiment folder name under artifacts/experiments. If omitted, a timestamped name is created.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be greater than or equal to 0")
    if args.concurrency <= 0:
        parser.error("--concurrency must be greater than 0")
    if args.pause_ms < 0:
        parser.error("--pause-ms must be greater than or equal to 0")
    if args.show_failures < 0:
        parser.error("--show-failures must be greater than or equal to 0")
    return args


def load_queries(path: Path, *, split: str, limit: int) -> list[QueryRow]:
    queries: list[QueryRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row_split = row["split"]
            if split != "all" and row_split != split:
                continue
            queries.append(
                QueryRow(
                    query_id=row["query_id"],
                    query=row["query"],
                    split=row_split,
                )
            )
            if limit and len(queries) >= limit:
                break
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            qrels[row["query_id"]][row["doc_id"]] = int(row["relevance"])
    return dict(qrels)


def hit_rate_at_k(sample: EvalSample, *, k: int) -> float:
    return 1.0 if any(doc_id in sample.relevant_docs for doc_id in sample.retrieved_doc_ids[:k]) else 0.0


def recall_at_k(sample: EvalSample, *, k: int) -> float:
    top_docs = set(sample.retrieved_doc_ids[:k])
    matched = sum(1 for doc_id in sample.relevant_docs if doc_id in top_docs)
    return matched / len(sample.relevant_docs) if sample.relevant_docs else 0.0


def mrr_at_k(sample: EvalSample, *, k: int) -> float:
    for rank, doc_id in enumerate(sample.retrieved_doc_ids[:k], start=1):
        if doc_id in sample.relevant_docs:
            return 1.0 / rank
    return 0.0


def dcg_at_k(sample: EvalSample, *, k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(sample.retrieved_doc_ids[:k], start=1):
        relevance = sample.relevant_docs.get(doc_id, 0)
        if relevance <= 0:
            continue
        gain = (2**relevance) - 1
        dcg += gain / math.log2(rank + 1)
    return dcg


def idcg_at_k(sample: EvalSample, *, k: int) -> float:
    ideal_relevances = sorted(sample.relevant_docs.values(), reverse=True)[:k]
    score = 0.0
    for rank, relevance in enumerate(ideal_relevances, start=1):
        gain = (2**relevance) - 1
        score += gain / math.log2(rank + 1)
    return score


def ndcg_at_k(sample: EvalSample, *, k: int) -> float:
    ideal = idcg_at_k(sample, k=k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(sample, k=k) / ideal


def summarize(samples: list[EvalSample], *, k: int) -> dict[str, float]:
    hit_rates = [hit_rate_at_k(sample, k=k) for sample in samples]
    recalls = [recall_at_k(sample, k=k) for sample in samples]
    mrrs = [mrr_at_k(sample, k=k) for sample in samples]
    ndcgs = [ndcg_at_k(sample, k=k) for sample in samples]
    return {
        "queries": float(len(samples)),
        f"hit_rate@{k}": mean(hit_rates) if hit_rates else 0.0,
        f"recall@{k}": mean(recalls) if recalls else 0.0,
        f"mrr@{k}": mean(mrrs) if mrrs else 0.0,
        f"ndcg@{k}": mean(ndcgs) if ndcgs else 0.0,
    }


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile of an empty list")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = ratio * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    lower_value = ordered[lower]
    upper_value = ordered[upper]
    return lower_value + (upper_value - lower_value) * (position - lower)


def summarize_pipeline_timings(samples: list[EvalSample]) -> dict[str, float]:
    values = [sample.pipeline_ms for sample in samples]
    if not values:
        return {
            "avg": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "avg": mean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def resolve_experiment_name(raw_name: str | None) -> str:
    if raw_name:
        return raw_name
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def experiment_dir(experiment_name: str) -> Path:
    return EXPERIMENTS_ROOT / experiment_name


def resolve_output_json_path(raw_path: str | None, *, split: str, experiment_name: str) -> Path:
    if raw_path:
        return Path(raw_path)
    return experiment_dir(experiment_name) / f"metrics_{split}.json"


def per_query_output_path(summary_path: Path) -> Path:
    return summary_path.with_name(f"{summary_path.stem}_per_query.jsonl")


def first_relevant_rank(sample: EvalSample, *, k: int) -> int | None:
    for rank, doc_id in enumerate(sample.retrieved_doc_ids[:k], start=1):
        if doc_id in sample.relevant_docs:
            return rank
    return None


def per_query_record(sample: EvalSample) -> dict[str, object]:
    return {
        "query_id": sample.query_id,
        "query": sample.query,
        "pipeline_ms": sample.pipeline_ms,
        "expected_doc_ids": sorted(sample.relevant_docs),
        "first_relevant_rank@5": first_relevant_rank(sample, k=5),
        "first_relevant_rank@10": first_relevant_rank(sample, k=10),
        "hit@5": hit_rate_at_k(sample, k=5),
        "hit@10": hit_rate_at_k(sample, k=10),
        "recall@5": recall_at_k(sample, k=5),
        "recall@10": recall_at_k(sample, k=10),
        "rr@5": mrr_at_k(sample, k=5),
        "rr@10": mrr_at_k(sample, k=10),
        "ndcg@5": ndcg_at_k(sample, k=5),
        "ndcg@10": ndcg_at_k(sample, k=10),
        "top_10_doc_ids": sample.retrieved_doc_ids[:10],
    }


def write_per_query_results(path: Path, samples: list[EvalSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(per_query_record(sample), ensure_ascii=False))
            handle.write("\n")


async def _evaluate_query(
    *,
    service: OpenSearchRetrievalService,
    query_row: QueryRow,
    relevant_docs: dict[str, int],
    pause_seconds: float,
) -> EvalSample:
    started_at = perf_counter()
    items, _timings = await service.search(query_row.query)
    pipeline_ms = (perf_counter() - started_at) * 1000
    if pause_seconds > 0:
        await asyncio.sleep(pause_seconds)
    return EvalSample(
        query_id=query_row.query_id,
        query=query_row.query,
        pipeline_ms=pipeline_ms,
        retrieved_doc_ids=[item.item_id for item in items],
        relevant_docs=relevant_docs,
    )


async def _run_worker_pool(
    *,
    service: OpenSearchRetrievalService,
    work_items: list[tuple[QueryRow, dict[str, int]]],
    concurrency: int,
    pause_seconds: float,
) -> list[EvalSample]:
    queue: asyncio.Queue[tuple[QueryRow, dict[str, int]] | None] = asyncio.Queue()
    samples: list[EvalSample] = []
    progress = tqdm(total=len(work_items), desc="Evaluating", unit="query", file=sys.stderr)

    for work_item in work_items:
        queue.put_nowait(work_item)
    for _ in range(concurrency):
        queue.put_nowait(None)

    async def worker() -> None:
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                query_row, relevant_docs = item
                sample = await _evaluate_query(
                    service=service,
                    query_row=query_row,
                    relevant_docs=relevant_docs,
                    pause_seconds=pause_seconds,
                )
                samples.append(sample)
                progress.update(1)
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await queue.join()
    finally:
        for worker in workers:
            await worker
        progress.close()
    return samples


async def _run_eval(args: argparse.Namespace) -> tuple[dict[str, object], list[EvalSample], list[EvalSample]]:
    queries = load_queries(Path(args.queries_path), split=args.split, limit=args.limit)
    qrels = load_qrels(Path(args.qrels_path))
    pause_seconds = args.pause_ms / 1000.0

    if not queries:
        raise SystemExit("No queries selected for evaluation")

    settings = get_settings()
    service = OpenSearchRetrievalService(
        settings=settings,
        embedder=SentenceTransformerEmbedder(settings),
        store=OpenSearchStore(settings),
    )
    await service.preload()

    work_items = [
        (query_row, relevant_docs)
        for query_row in queries
        if (relevant_docs := qrels.get(query_row.query_id)) is not None
    ]

    started_at = perf_counter()

    try:
        samples = await _run_worker_pool(
            service=service,
            work_items=work_items,
            concurrency=args.concurrency,
            pause_seconds=pause_seconds,
        )
    finally:
        await service.close()

    elapsed_seconds = perf_counter() - started_at
    samples = sorted(samples, key=lambda sample: sample.query_id)
    failures = [sample for sample in samples if hit_rate_at_k(sample, k=10) == 0.0]
    summary_at_5 = summarize(samples, k=5)
    summary_at_10 = summarize(samples, k=10)
    pipeline_timing = summarize_pipeline_timings(samples)
    output = {
        "backend": "direct",
        "split": args.split,
        "concurrency": args.concurrency,
        "query_batch_max_size": settings.query_batch_max_size,
        "query_batch_wait_ms": settings.query_batch_wait_ms,
        "evaluated_queries": int(summary_at_10["queries"]),
        "elapsed_seconds": elapsed_seconds,
        "queries_per_second": (len(samples) / elapsed_seconds) if elapsed_seconds > 0 else 0.0,
        "pipeline_ms": pipeline_timing,
        "metrics": {
            **{key: value for key, value in summary_at_5.items() if key != "queries"},
            **{key: value for key, value in summary_at_10.items() if key != "queries"},
        },
        "failures_shown": min(args.show_failures, len(failures)),
    }
    return output, failures, samples


def main() -> int:
    args = parse_args()
    output, failures, samples = asyncio.run(_run_eval(args))
    experiment_name = resolve_experiment_name(args.experiment_name)
    experiment_root = experiment_dir(experiment_name)
    output_json_path = resolve_output_json_path(args.output_json, split=args.split, experiment_name=experiment_name)
    per_query_path = per_query_output_path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    per_query_path.parent.mkdir(parents=True, exist_ok=True)
    output["experiment_name"] = experiment_name
    output["experiment_dir"] = str(experiment_root)
    output["output_json"] = str(output_json_path)
    output["per_query_jsonl"] = str(per_query_path)
    output_json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    write_per_query_results(per_query_path, samples)
    print(json.dumps(output, ensure_ascii=False, indent=2))

    if args.show_failures > 0 and failures:
        print("\nTop failures:")
        for sample in failures[: args.show_failures]:
            expected = sorted(sample.relevant_docs)
            top_docs = sample.retrieved_doc_ids[:10]
            print(
                json.dumps(
                    {
                        "query_id": sample.query_id,
                        "query": sample.query,
                        "expected_doc_ids": expected,
                        "top_10_doc_ids": top_docs,
                    },
                    ensure_ascii=False,
                )
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
